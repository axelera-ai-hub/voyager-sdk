# Copyright Axelera AI, 2023
from __future__ import annotations

import builtins
import contextlib
import logging
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tarfile
import time
import types
from unittest.mock import MagicMock, call, patch
import zipfile

import numpy as np
import psutil
import pyopencl
import pytest
from strictyaml import Any

from axelera.app import utils, yaml


def test_load_yaml_no_file():
    with pytest.raises(FileNotFoundError):
        utils.load_yaml_by_reference("no_file.yaml", {}, Any())


def test_load_yaml_no_substitutions():
    with patch("pathlib.Path.read_text", return_value="not yaml"):
        assert "not yaml" == utils.load_yaml_by_reference("no_yaml.yaml", {}, Any())


def test_load_yaml_unterminated_substitutions():
    with patch("pathlib.Path.read_text", return_value="x: ${{"):
        assert {"x": "${{"} == utils.load_yaml_by_reference("no_yaml.yaml", {}, Any())


@pytest.mark.parametrize(
    "test_name,input,refs,expected",
    [
        (
            "as_taken_from_template",
            "letterbox:\n  width: ${{input_width}}\n  height: ${{input_height}}",
            dict(input_width=100, input_height=200),
            {"letterbox": {"width": 100, "height": 200}},
        ),
        (
            "special_values",
            "values: ${{i}} ${{x}} ${{y}} ${{z}}",
            dict(i="s", x=None, y=True, z=False),
            {"values": "s null true false"},
        ),
        (
            "expansion works when the value is a list entry",
            "values:\n - ${{i}}\n - ${{x}}\n - ${{y}}\n - ${{z}}",
            dict(i="s", x=None, y=True, z=False),
            {"values": ["s", None, True, False]},
        ),
        (
            "expansion works in the key",  # which may or may not be desired?
            "value${{i}}: ${{i}} ${{x}} ${{y}} ${{z}}",
            dict(i="s", x=None, y=True, z=False),
            {"values": "s null true false"},
        ),
        (
            "expr evaluation",
            'values: ${str(42//3) + "x"}',
            dict(),
            {"values": "14x"},
        ),
        (
            "expr evaluation referencing a refs key",
            'values: ${str(i//3) + "x"}',
            dict(i=18),
            {"values": "6x"},
        ),
        (
            "expr evaluation in a list",
            "values:\n - ${42//3}",
            dict(),
            {"values": [14]},
        ),
        (
            "default value",
            "values: ${{i:default_i}} ${{j:default_j}}",
            dict(i="actual_i"),
            {"values": "actual_i default_j"},
        ),
        (
            "default value integer and specials",
            "values:\n"
            " - ${{i:nope}}\n"
            " - ${{j:14}}\n"
            " - ${{k:null}}\n"
            " - ${{l:true}}\n"
            " - ${{m:false}}",
            dict(i="actual_i"),
            {"values": ["actual_i", 14, None, True, False]},
        ),
    ],
)
def test_load_yaml_substitutions(test_name, input, refs, expected, caplog):
    with patch("pathlib.Path.read_text", return_value=input):
        assert expected == utils.load_yaml_by_reference("inp.yaml", refs, Any())
    assert "" == caplog.text


def test_load_yaml_unmatched_substitutions_raise_err_log(caplog):
    input = "values: ${{i}}"
    with patch("pathlib.Path.read_text", return_value=input):
        assert {"values": "${{i}}"} == utils.load_yaml_by_reference("inp.yaml", {"I": ""}, Any())
    assert "inp.yaml: Variable i missing argument from {'I'" in caplog.text


def test_load_yaml_unmatched_substitutions_in_comments_ignored(caplog):
    input = "values:\n - ok\n# - ${{also_ok}}"
    with patch("pathlib.Path.read_text", return_value=input):
        assert {"values": ["ok"]} == utils.load_yaml_by_reference("inp", {}, Any())
    assert "" == caplog.text


@pytest.mark.skip(reason="TODO filter unsafe evals")
@pytest.mark.parametrize(
    "test_name,input,refs,expected",
    [
        (
            "naughty eval (ought not eval)",
            "values: ${exit(42//3)}",
            dict(),
            {"values": "${exit(42//3)}"},
        ),
    ],
)
def test_load_yaml_unsafe_evals(test_name, input, refs, expected):
    with patch("pathlib.Path.read_text", return_value=input):
        assert expected == utils.load_yaml_by_reference("inp.yaml", refs)


def test_load_labels_empty_path():
    assert utils.load_labels("") == []


def test_load_labels_file_not_found():
    with patch.object(pathlib.Path, 'exists', return_value=False):
        with pytest.raises(FileNotFoundError):
            utils.load_labels("nonexistent_file.names")


def test_load_labels_plain_text_file(tmp_path):
    # Using pytest's tmp_path fixture for better temporary file handling
    temp_file = tmp_path / "labels.names"
    temp_file.write_text("person\nbicycle\ncar\n\n")  # Include empty line to test filtering

    assert utils.load_labels(str(temp_file)) == ["person", "bicycle", "car"]


def test_load_labels_yaml_dict_format(tmp_path):
    temp_file = tmp_path / "labels.yaml"
    temp_file.write_text(
        """
names:
  0: person
  1: bicycle
  2: car
  3: motorcycle
    """
    )

    assert utils.load_labels(str(temp_file)) == ["person", "bicycle", "car", "motorcycle"]


def test_load_labels_yaml_list_format(tmp_path):
    temp_file = tmp_path / "labels.yml"
    temp_file.write_text(
        """
names: ['guns', 'knife', 'sword']
    """
    )

    assert utils.load_labels(str(temp_file)) == ['guns', 'knife', 'sword']


def test_load_labels_yaml_missing_names(tmp_path):
    temp_file = tmp_path / "labels.yaml"
    temp_file.write_text(
        """
other_key: value
    """
    )

    with pytest.raises(ValueError) as excinfo:
        utils.load_labels(str(temp_file))
    assert "must contain a 'names' key" in str(excinfo.value)


def test_load_labels_yaml_invalid_names_type(tmp_path):
    temp_file = tmp_path / "labels.yaml"
    temp_file.write_text(
        """
names: "invalid string type"
    """
    )

    with pytest.raises(ValueError) as excinfo:
        utils.load_labels(str(temp_file))
    assert "must be either a list or dictionary" in str(excinfo.value)


def test_load_labels_yaml_unordered_dict_keys(tmp_path):
    temp_file = tmp_path / "labels.yaml"
    temp_file.write_text(
        """
names:
  2: car
  0: person
  3: motorcycle
  1: bicycle
    """
    )

    # Should be ordered by key, not by appearance in file
    assert utils.load_labels(str(temp_file)) == ["person", "bicycle", "car", "motorcycle"]


def test_is_method_overriden():
    class BaseClass:
        def some_method(self):
            pass

    class DerivedClass(BaseClass):
        def some_method(self):
            pass

    class AnotherDerivedClass(BaseClass):
        pass

    class OtherBase:
        pass

    class MultipleInheritence(OtherBase, DerivedClass):
        pass

    class NegativeMultipleInheritence(OtherBase, AnotherDerivedClass):
        pass

    base = BaseClass()
    derived = DerivedClass()
    another_derived = AnotherDerivedClass()
    multiple_inheritence = MultipleInheritence()
    negative_multiple_inheritence = NegativeMultipleInheritence()

    assert utils.is_method_overridden(base, 'some_method') == False
    assert utils.is_method_overridden(derived, 'some_method') == True
    assert utils.is_method_overridden(another_derived, 'some_method') == False
    assert utils.is_method_overridden(multiple_inheritence, 'some_method') == True
    assert utils.is_method_overridden(negative_multiple_inheritence, 'some_method') == False


def mock_time(*times):
    times = list(times)

    def mock_time():
        return times.pop(0)

    return mock_time


def test_catchtime_no_logger():
    with patch.object(time, 'perf_counter', mock_time(0.1, 0.5, 0.7, 1.0)):
        with utils.catchtime() as t:
            interim = t.time
        assert interim == 0.4
        assert t.time == 0.6


def test_catchtime():
    messages = []
    with patch.object(time, 'perf_counter', mock_time(0.1, 0.5, 0.7, 1.0)):
        with utils.catchtime('test', messages.append) as t:
            interim = t.time
        assert messages == ['test took 600.000 mseconds']
        assert interim == 0.4
        assert t.time == 0.6


def test_catchtime_reset():
    messages = []
    with patch.object(time, 'perf_counter', mock_time(0.1, 0.5, 0.7, 1.0)):
        with utils.catchtime('test', messages.append) as t:
            t.reset()
            interim = t.time
        assert messages == ['test took 500.000 mseconds']
        np.testing.assert_allclose([interim], [0.2])
        assert t.time == 0.5


def test_catchtime_early_stop():
    messages = []
    with patch.object(time, 'perf_counter', mock_time(0.1, 0.5, 0.7, 1.0)) as mock:
        with utils.catchtime('test', messages.append) as t:
            interim = t.time
            t.stop()
            assert mock() == 1.0  # advance time a bit
        assert messages == ['test took 600.000 mseconds']
        assert interim == 0.4
        assert t.time == 0.6


@pytest.mark.parametrize(
    'res, times, output',
    [
        ('s', [0.1, 0.5], 'test took 0.400 seconds'),
        ('m', [0.1, 0.5], 'test took 400.000 mseconds'),
        ('u', [0.1, 0.5], 'test took 400000.000 useconds'),
        ('', [0.1, 1.5], 'test took 1.400 seconds'),
        ('', [0.1, 0.5], 'test took 400.000 mseconds'),
        ('', [0.1, 0.10001], 'test took 10.000 useconds'),
    ],
)
def test_catchtime_resolution(res, times, output):
    messages = []
    with patch.object(time, 'perf_counter', mock_time(*times)):
        with utils.catchtime('test', messages.append, res) as t:
            pass
        assert messages == [output]


def test_catchtime_invalid_resolution():
    with pytest.raises(ValueError, match='Invalid resolution oops for timer, valid are '):
        messages = []
        with utils.catchtime('test', messages.append, 'oops'):
            pass

    with pytest.raises(ValueError, match='Invalid resolution oops for timer, valid are '):
        messages = []
        with utils.catchtime('test', messages.append, 'oops'):
            pass


@patch('psutil.Process')
def test_catch_resources_current_process(mock_process):
    mock_process.return_value.memory_info.return_value.rss = 1024 * 1024 * 10  # 10 MB
    mock_process.return_value.cpu_percent.return_value = 50.0

    with utils.catch_resources(interval=0.01) as monitor:
        mock_process.return_value.memory_info.return_value.rss = 1024 * 1024 * 20  # 20 MB
        mock_process.return_value.cpu_percent.return_value = 60.0
        time.sleep(0.1)
        mock_process.return_value.memory_info.return_value.rss = 1024 * 1024 * 15  # 15 MB
        mock_process.return_value.cpu_percent.return_value = 55.0
        time.sleep(0.1)

    assert monitor.peak_memory == 20.0
    assert monitor.peak_cpu == 60.0


def test_catch_resources_counts_the_memory_of_a_child_process():
    # A launcher that runs its work in a child, as `axzoo build` runs a recipe: sampling the
    # launcher alone reads as its own small footprint, not the work.
    child = 'b = bytearray(200 * 1024 * 1024); import time; time.sleep(3)'
    parent = f'import subprocess, sys; subprocess.run([sys.executable, "-c", {child!r}])'
    process = subprocess.Popen([sys.executable, '-c', parent])
    try:
        with utils.catch_resources(process.pid, interval=0.05) as monitor:
            process.wait()
    finally:
        process.kill()
    assert monitor.peak_memory > 200


def test_catch_resources_takes_no_zero_sample_after_the_process_exits():
    # perf-report keeps the monitor open after the process exits; a tick then reads nothing,
    # and a zero recorded there would pull the averages down.
    process = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(0.5)'])
    with utils.catch_resources(process.pid, interval=0.05) as monitor:
        process.wait()
        time.sleep(0.3)
    assert monitor.memory_snapshots and 0.0 not in monitor.memory_snapshots


@pytest.mark.skipif(sys.platform != 'linux', reason='zombie processes are a POSIX notion')
def test_catch_resources_takes_no_sample_from_an_exited_unreaped_process():
    # Between a child's exit and its parent's wait() it is a zombie, and psutil reports a
    # zombie's rss as 0 instead of raising, so a tick landing there recorded a 0.0. Hold the
    # child in that state for the whole monitored window, so the race is not left to timing.
    process = subprocess.Popen([sys.executable, '-c', 'pass'])
    deadline = time.monotonic() + 10
    while psutil.Process(process.pid).status() != psutil.STATUS_ZOMBIE:
        assert time.monotonic() < deadline, 'the child never exited'
        time.sleep(0.01)
    try:
        with utils.catch_resources(process.pid, interval=0.02) as monitor:
            time.sleep(0.2)
    finally:
        process.wait()
    assert 0.0 not in monitor.memory_snapshots


@patch('axelera.app.utils.SystemResourceMonitor')
def test_catch_resources_with_logger(mock_monitor_class):
    mock_logger = MagicMock()

    # Create a mock instance of SystemResourceMonitor
    mock_monitor = MagicMock()
    mock_monitor.peak_memory = 20.0
    mock_monitor.peak_cpu = 60.0
    mock_monitor.average_memory = 17.5
    mock_monitor.average_cpu = 57.5
    mock_monitor.memory_snapshots = [20.0, 15.0]
    mock_monitor.cpu_snapshots = [60.0, 55.0]

    # Make the mock class return our mock instance
    mock_monitor_class.return_value = mock_monitor

    with utils.catch_resources(pid=1234, task_name='Test Task', logger=mock_logger, interval=0.1):
        pass

    # Check if the peak memory usage was logged correctly
    mock_logger.assert_any_call('[Test Task] Peak Memory Usage: 20.00 MB')
    mock_logger.assert_any_call('[Test Task] Average CPU Usage: 57.50%')
    mock_logger.assert_any_call('[Test Task] Average Memory Usage: 17.50 MB')
    mock_logger.assert_any_call('[Test Task] Peak CPU Usage: 60.00%')

    # Verify that the monitor methods were called
    mock_monitor.start.assert_called_once()
    mock_monitor.stop.assert_called_once()


@patch('threading.Thread')
def test_catch_resources_current_process_averages_with_loggrt(mock_thread):
    # This prevents the thread from happening at all, so we manually inject the values
    mock_logger = MagicMock()
    with utils.catch_resources(
        task_name='Test Task', logger=mock_logger, interval=0.01
    ) as monitor:
        monitor.memory_snapshots.extend([20.0, 15.0])
        monitor.cpu_snapshots.extend([60.0, 55.0])

    assert call('[Test Task] Peak Memory Usage: 20.00 MB') in mock_logger.mock_calls
    assert call('[Test Task] Average Memory Usage: 17.50 MB') in mock_logger.mock_calls
    assert call('[Test Task] Peak CPU Usage: 60.00%') in mock_logger.mock_calls
    assert call('[Test Task] Average CPU Usage: 57.50%') in mock_logger.mock_calls


def create_tar_gz_archive(file_path):
    tmp_path = file_path.parent
    nested_dir1 = tmp_path / "dir1"
    nested_dir2 = nested_dir1 / "dir2"
    nested_dir2.mkdir(parents=True, exist_ok=True)
    sample_txt_file = nested_dir2 / 'sample.txt'

    with open(sample_txt_file, 'w') as f:
        f.write('This is a sample file.')

    with tarfile.open(file_path, 'w:gz') as tar:
        tar.add(nested_dir1, arcname='dir1')

    shutil.rmtree(nested_dir1)


def create_zip_archive(file_path):
    tmp_path = file_path.parent
    nested_dir1 = tmp_path / "dir1"
    nested_dir2 = nested_dir1 / "dir2"
    nested_dir2.mkdir(parents=True, exist_ok=True)
    sample_txt_file = nested_dir2 / 'sample.txt'

    with open(sample_txt_file, 'w') as f:
        f.write('This is a sample file.')

    with zipfile.ZipFile(file_path, 'w') as zipf:
        zipf.write(sample_txt_file, arcname='dir1/dir2/sample.txt')

    shutil.rmtree(nested_dir1)


def test_extract_unsupported_format(tmp_path):
    unsupported_file = tmp_path / 'unsupported.7z'
    unsupported_file.write_text('This is an unsupported file format.')


def test_extract_invalid_file(tmp_path):
    non_existent_file = pathlib.Path(tmp_path) / 'non_existent.tar.gz'
    with pytest.raises(RuntimeError):
        utils.extract(non_existent_file, drop_dirs=1)


def test_extract_supported_formats(tmp_path):
    # Test .tar.gz format
    tar_gz_file = pathlib.Path(tmp_path) / 'sample.tar.gz'
    create_tar_gz_archive(tar_gz_file)
    utils.extract(tar_gz_file, drop_dirs=0)
    assert (tar_gz_file.parent / 'dir1' / 'dir2' / 'sample.txt').exists()

    # Test .tgz format
    tgz_file = pathlib.Path(tmp_path) / 'sample.tgz'
    create_tar_gz_archive(tgz_file)
    utils.extract(tgz_file, drop_dirs=0)
    assert (tgz_file.parent / 'dir1' / 'dir2' / 'sample.txt').exists()

    # Test .zip format
    zip_file = pathlib.Path(tmp_path) / 'sample.zip'
    create_zip_archive(zip_file)
    utils.extract(zip_file, drop_dirs=0)
    assert (zip_file.parent / 'dir1' / 'dir2' / 'sample.txt').exists()


def test_extract_dest(tmp_path):
    # Test .tar.gz format
    tar_gz_file = pathlib.Path(tmp_path) / 'sample.tar.gz'
    create_tar_gz_archive(tar_gz_file)
    dest = pathlib.Path(tmp_path) / 'dest_dir0'
    utils.extract(tar_gz_file, drop_dirs=0, dest=dest)
    assert (dest / 'dir1' / 'dir2' / 'sample.txt').exists()

    # Test .tgz format
    tgz_file = pathlib.Path(tmp_path) / 'sample.tgz'
    create_tar_gz_archive(tgz_file)
    dest = pathlib.Path(tmp_path) / 'dest_dir1'
    utils.extract(tgz_file, drop_dirs=0, dest=dest)
    assert (dest / 'dir1' / 'dir2' / 'sample.txt').exists()

    # Test .zip format
    zip_file = pathlib.Path(tmp_path) / 'sample.zip'
    create_zip_archive(zip_file)
    dest = pathlib.Path(tmp_path) / 'dest_dir2'
    utils.extract(zip_file, drop_dirs=0, dest=dest)
    assert (dest / 'dir1' / 'dir2' / 'sample.txt').exists()


def test_extract_drop_dirs(tmp_path):
    # Test .tar.gz format
    tar_gz_file = pathlib.Path(tmp_path) / 'sample.tar.gz'
    create_tar_gz_archive(tar_gz_file)

    utils.extract(tar_gz_file, drop_dirs=1)
    assert not (tar_gz_file.parent / 'dir1' / 'sample.txt').exists()
    assert (tar_gz_file.parent / 'dir2' / 'sample.txt').exists()

    utils.extract(tar_gz_file, drop_dirs=2)
    assert (tar_gz_file.parent / 'sample.txt').exists()

    # Test .zip format
    zip_file = pathlib.Path(tmp_path) / 'sample.zip'
    create_zip_archive(zip_file)

    utils.extract(zip_file, drop_dirs=1)
    assert not (zip_file.parent / 'dir1' / 'sample.txt').exists()
    assert (zip_file.parent / 'dir2' / 'sample.txt').exists()

    utils.extract(zip_file, drop_dirs=2)
    assert (zip_file.parent / 'sample.txt').exists()


@pytest.mark.parametrize(
    'out, expected, expected_level, expected_log',
    [
        (subprocess.CalledProcessError, False, logging.DEBUG, 'Could not exec vainfo'),
        ('nothing', False, logging.DEBUG, 'Did not find VA-API in vainfo output'),
        (
            'blurb\nvleading vainfo: Supported profile and entrypoints,\nmore',
            True,
            logging.DEBUG,
            'Did not find VA-API in vainfo output',
        ),
    ],
)
def test_is_vaapi_available_x86(caplog, out, expected, expected_level, expected_log):
    caplog.set_level(logging.DEBUG)

    class Out:
        stdout = out

    def run(cmd, **kwargs):
        assert cmd == ['vainfo']
        if out is subprocess.CalledProcessError:
            raise out(1, 'cmd')
        return Out()

    class Uname:
        machine = 'x86_64'

    with patch('platform.uname', return_value=Uname):
        with patch.object(subprocess, 'run', run) as m:
            assert utils.is_vaapi_available() == expected
    if expected:
        assert caplog.text == ''
    else:
        assert expected_log in caplog.text
        assert expected_level in [x.levelno for x in caplog.get_records('call')]


def test_is_vaapi_available_aarch64(caplog):
    caplog.set_level(logging.DEBUG)

    def run(cmd, **kwargs):
        assert False, "On arm we should not try to use vaapi"

    class Uname:
        machine = 'aarch64'

    with patch('platform.uname', return_value=Uname):
        with patch.object(subprocess, 'run', run) as m:
            assert utils.is_vaapi_available() is False
    assert caplog.text == '', 'We do not expect any logged output on arm'


def test_is_vaapi_available_cmd_failure():
    with patch.object(subprocess, 'run') as m:
        m.side_effect = subprocess.CalledProcessError(1, 'cmd')
        assert not utils.is_vaapi_available()


CPU = pyopencl.device_type.CPU
GPU = pyopencl.device_type.GPU
ACC = pyopencl.device_type.ACCELERATOR


@pytest.mark.parametrize(
    'platforms, expected, expected_msgs',
    [
        ([], False, ['No OpenCL platforms found']),
        ([[CPU]], False, ['Only OpenCL CPU devices found']),
        ([[CPU]], False, ['Only OpenCL CPU devices found']),
        ([[ACC]], False, ['No OpenCL GPU or CPU devices found']),
        ([[CPU], [ACC]], False, ['Only OpenCL CPU devices found']),
        ([[GPU], [ACC]], True, []),
        ([[GPU], [CPU]], True, []),
        ([[CPU], [ACC, GPU], []], True, []),
        ([[CPU], [GPU], [ACC]], True, []),
        (RuntimeError('spam'), False, ['Failed to get OpenCL platforms', 'spam']),
        ([RuntimeError('spam')], False, ['Failed to get OpenCL devices for platform ', 'spam']),
    ],
)
def test_is_opencl_available(caplog, platforms, expected, expected_msgs):
    caplog.set_level(logging.WARNING)  # just test warning messages

    class Mod:
        device_type = pyopencl.device_type

        def get_platforms(self):
            if isinstance(platforms, Exception):
                raise platforms
            return [Platform(f'plat{n}', devices) for n, devices in enumerate(platforms)]

    class Platform:
        def __init__(self, name, devices):
            self.name = name
            self.devices = devices

        def get_devices(self, dtype):
            if isinstance(self.devices, Exception):
                raise self.devices
            return [Device(f'dev{n}/{d}') for n, d in enumerate(self.devices) if (d & dtype) != 0]

    class Device:
        def __init__(self, name):
            self.name = name

    with patch.dict(sys.modules, {'pyopencl': Mod()}):
        assert utils.is_opencl_available() == expected
    for expected_msg in expected_msgs:
        assert expected_msg in caplog.text
    #  One line, so a run that goes on to use Vulkan is not buried in OpenCL advice.
    assert len(caplog.records) == (0 if expected else 1)


@pytest.mark.parametrize(
    'platforms, expected',
    [
        ([], False),
        ([[CPU]], True),
        ([[GPU]], True),
        ([[ACC]], False),
        (RuntimeError('spam'), False),
    ],
)
def test_opencl_unavailable_reason_accepts_a_cpu_device(platforms, expected):
    #  --enable-opencl is how a CPU device is forced, so only no device at all fails.
    class Mod:
        device_type = pyopencl.device_type

        def get_platforms(self):
            if isinstance(platforms, Exception):
                raise platforms
            return [Platform(devices) for devices in platforms]

    class Platform:
        name = 'plat'

        def __init__(self, devices):
            self.devices = devices

        def get_devices(self, dtype):
            return [Device() for d in self.devices if (d & dtype) != 0]

    class Device:
        name = 'dev'

    with patch.dict(sys.modules, {'pyopencl': Mod()}):
        assert (utils.opencl_unavailable_reason() == '') == expected


def test_opencl_unavailable_reason_trusts_the_flag_without_pyopencl():
    #  Detection cannot run, so --enable-opencl is how its false negative is overridden.
    with patch.dict(sys.modules, {'pyopencl': None}):
        assert utils.opencl_unavailable_reason() == ''


def test_is_vulkan_available_with_a_library_that_predates_the_probe():
    with patch('ctypes.CDLL', return_value=MagicMock(spec=[])):
        assert utils.is_vulkan_available() is False


@pytest.mark.parametrize(
    'hardware_only, symbol',
    [(False, 'ax_vulkan_compute_available'), (True, 'ax_vulkan_compute_on_hardware')],
)
def test_is_vulkan_available_asks_for_hardware_only_when_told(hardware_only, symbol):
    lib = MagicMock(spec=[symbol])
    getattr(lib, symbol).return_value = True
    with patch('ctypes.CDLL', return_value=lib):
        assert utils.is_vulkan_available(hardware_only=hardware_only) is True


def test_is_opencl_available_import_error():
    with patch.object(builtins, '__import__') as m:
        m.side_effect = ImportError('ham')
        assert not utils.is_opencl_available()


@pytest.mark.parametrize(
    'platforms, khr_device_reports, expected',
    [
        ([], False, False),
        # device present but no dma-buf extension at all
        ([([CPU], '')], False, False),
        # ARM extension alone is sufficient
        ([([CPU], 'cl_arm_import_memory_dma_buf')], False, True),
        # both KHR extensions together are sufficient
        ([([GPU], 'cl_khr_external_memory cl_khr_external_memory_dma_buf')], False, True),
        # only one of the two KHR extensions is not sufficient
        ([([GPU], 'cl_khr_external_memory_dma_buf')], False, False),
        ([([GPU], 'cl_khr_external_memory')], False, False),
        # cl_khr_external_memory alone, but the device reports dma-buf support via
        # CL_DEVICE_EXTERNAL_MEMORY_IMPORT_HANDLE_TYPES_KHR: extra accept-path for
        # drivers that don't advertise the cl_khr_external_memory_dma_buf string
        ([([GPU], 'cl_khr_external_memory')], True, True),
        # the device-level fallback is only consulted when cl_khr_external_memory
        # is present at all; a device reporting True here shouldn't matter otherwise
        ([([GPU], '')], True, False),
        # extension present but no usable device on that platform
        ([([ACC], 'cl_arm_import_memory_dma_buf')], False, False),
        # first platform lacks it, second has it
        ([([CPU], ''), ([GPU], 'cl_arm_import_memory_dma_buf')], False, True),
        # get_devices raising on one platform doesn't stop the scan
        ([RuntimeError('spam'), ([CPU], 'cl_arm_import_memory_dma_buf')], False, True),
    ],
)
def test_can_import_dmabuf(platforms, khr_device_reports, expected):
    class Mod:
        device_type = pyopencl.device_type

        def get_platforms(self):
            return [Platform(f'plat{n}', p) for n, p in enumerate(platforms)]

    class Platform:
        def __init__(self, name, spec):
            self.name = name
            self._spec = spec
            self.extensions = spec[1] if not isinstance(spec, Exception) else ''

        def get_devices(self, dtype):
            if isinstance(self._spec, Exception):
                raise self._spec
            devices, _extensions = self._spec
            return [Device(f'dev{n}') for n, d in enumerate(devices) if (d & dtype) != 0]

    class Device:
        def __init__(self, name):
            self.name = name

    with patch.dict(sys.modules, {'pyopencl': Mod()}), patch.object(
        utils, '_device_reports_dmabuf_import_khr', return_value=khr_device_reports
    ):
        assert utils.can_import_dmabuf() == expected


def test_can_import_dmabuf_import_error():
    with patch.object(builtins, '__import__') as m:
        m.side_effect = ImportError('ham')
        assert not utils.can_import_dmabuf()


def test_can_import_dmabuf_khr_device_query_exception_does_not_abort_scan():
    class Mod:
        device_type = pyopencl.device_type

        def get_platforms(self):
            return [Platform('plat0', ([GPU], 'cl_khr_external_memory'))]

    class Platform:
        def __init__(self, name, spec):
            self.name = name
            self.extensions = spec[1]
            self._devices = spec[0]

        def get_devices(self, dtype):
            return [Device(f'dev{n}') for n, d in enumerate(self._devices) if (d & dtype) != 0]

    class Device:
        def __init__(self, name):
            self.name = name

    with patch.dict(sys.modules, {'pyopencl': Mod()}), patch.object(
        utils, '_device_reports_dmabuf_import_khr', side_effect=RuntimeError('boom')
    ):
        assert not utils.can_import_dmabuf()


@pytest.mark.parametrize(
    'find_library, cdll_error, size_query_ret, size, info_query_ret, handle_types, expected',
    [
        # OpenCL shared library not found on this system
        (None, False, 0, 0, 0, [], False),
        # library found but fails to load
        ('OpenCL', True, 0, 0, 0, [], False),
        # size-query call itself fails
        ('OpenCL', False, 1, 0, 0, [], False),
        # size-query succeeds but reports no handle types
        ('OpenCL', False, 0, 0, 0, [], False),
        # second call (fetching the handle types) fails
        ('OpenCL', False, 0, 4, 1, [], False),
        # handle types fetched, but dma-buf is not among them
        ('OpenCL', False, 0, 4, 0, [0x2066], False),
        # handle types fetched and dma-buf is among them
        ('OpenCL', False, 0, 8, 0, [0x2066, 0x2067], True),
    ],
)
def test_device_reports_dmabuf_import_khr(
    find_library, cdll_error, size_query_ret, size, info_query_ret, handle_types, expected
):
    class FakeDevice:
        int_ptr = 0x1234

    def fake_clGetDeviceInfo(device_id, param, arg_size, arg_value, arg_size_ret):
        if arg_size == 0:
            if size_query_ret == 0:
                arg_size_ret._obj.value = size
            return size_query_ret
        if info_query_ret == 0:
            for i, h in enumerate(handle_types):
                arg_value[i] = h
        return info_query_ret

    fake_libcl = MagicMock()
    fake_libcl.clGetDeviceInfo.side_effect = fake_clGetDeviceInfo

    with patch('ctypes.util.find_library', return_value=find_library):
        if cdll_error:
            with patch('ctypes.CDLL', side_effect=OSError('no lib')):
                assert utils._device_reports_dmabuf_import_khr(FakeDevice()) is False
        else:
            with patch('ctypes.CDLL', return_value=fake_libcl):
                assert utils._device_reports_dmabuf_import_khr(FakeDevice()) == expected


@pytest.mark.parametrize(
    "version, expected",
    [
        ("gl,4,5", ("gl", 4, 5)),
        ("gl,3,1", ("gl", 3, 1)),
        ("gl,3,3", ("gl", 3, 3)),
        ("gles,3,1", ("gles", 3, 1)),
        ("gles,3,2", ("gles", 3, 2)),
        ("gl,1,0", ("gl", 1, 0)),
        ("GLES,3,1", ("gles", 3, 1)),
        ("GL,3,3", ("gl", 3, 3)),
        ("gLeS,3,1", ("gles", 3, 1)),
    ],
)
def test_get_backend_opengl_version(version, expected):
    default = "gl,3,3"
    assert utils.get_backend_opengl_version(version, default) == expected


@pytest.mark.parametrize(
    "version", ["gl,3,1,1", "gl,3", "gl,3,", "gl", "gles", "cv,3,3", "gl,4.5", "g33"]
)
def test_get_backend_opengl_version_error(version):
    default = "gl,3,3"
    expected = ("gl", 3, 3)
    with patch('axelera.app.utils.LOG') as log:
        output = utils.get_backend_opengl_version(version, default)
    assert output == expected
    log.error.assert_any_call(f"Invalid OpenGL backend {version}, using default ({default})")


def test_is_opengl_available_import_error():
    utils.is_opengl_available.cache_clear()
    with patch.object(builtins, '__import__') as m:
        m.side_effect = ImportError('spam')
        assert not utils.is_opengl_available("gl,3,3")


@pytest.mark.parametrize('fail_on', ['', 'get_display', 'get_default_screen', 'get_best_config'])
def test_is_opengl_available(fail_on):
    class Mod:
        def get_display(self):
            if fail_on == 'get_display':
                raise RuntimeError('spam')
            return self

        def get_default_screen(self):
            if fail_on == 'get_default_screen':
                raise RuntimeError('spam')
            return self

        def get_best_config(self):
            if fail_on == 'get_best_config':
                raise RuntimeError('spam')
            return self

    mod = Mod()
    mod.display = mod
    expected = not fail_on
    utils.is_opengl_available.cache_clear()
    with patch.dict(sys.modules, {'pyglet': mod}):
        assert utils.is_opengl_available("gl,3,3") == expected


def create_test_files(tmp_path):
    (tmp_path / 'file1.txt').write_text("This is file 1.")
    (tmp_path / 'file2.txt').write_text("This is file 2.")
    (tmp_path / 'subfolder').mkdir()
    (tmp_path / 'subfolder/file3.txt').write_text("This is file 3 in a subfolder.")


def test_zipdir(tmp_path):
    create_test_files(tmp_path)
    zip_path = tmp_path / 'test_archive.zip'
    utils.zipdir(tmp_path, zip_path)

    assert zip_path.exists()
    with zipfile.ZipFile(zip_path, 'r') as zipf:
        namelist = zipf.namelist()
        assert 'file1.txt' in namelist
        assert 'file2.txt' in namelist
        assert 'subfolder/file3.txt' in namelist


def test_spinner():
    pytest.importorskip('alive_progress')
    with utils.spinner(1) as bar:
        bar.title('hello')
        bar()
    with utils.spinner() as bar:
        bar.title('world')
        bar()


def test_spinner_fallback(caplog):
    caplog.set_level(logging.INFO)

    with patch.object(builtins, '__import__') as m:
        m.side_effect = ImportError('spam')
        with utils.spinner(1) as bar:
            bar.title('hello')
            bar()
        with utils.spinner() as bar:
            bar.title('world')
            bar()
    assert 'hello' in caplog.text
    assert 'world' in caplog.text


@pytest.mark.parametrize(
    "labels, expected, exp_log",
    [
        (
            ["dog", "cat", "rabbit"],
            [("dog", 0), ("cat", 1), ("rabbit", 2)],
            None,
        ),  # basic case, no aliases
        (
            ["dog, spaniel", "cat, persian", "rabbit"],
            [("dog", 0), ("spaniel", 0), ("cat", 1), ("persian", 1), ("rabbit", 2)],
            None,
        ),  # aliases
        (
            ["dog", "dog, spaniel", "cat", "rabbit"],
            [("dog", 0), ("spaniel", 1), ("cat", 2), ("rabbit", 3)],
            "Dataset enumeration: Replacing class 1 label 'dog' with alias 'spaniel', as 'dog' already a base name for class 0",
        ),  # duplicate base name with alias substitute
        (
            ["dog", "dog, spaniel", "dog, spaniel, springer spaniel", "cat", "rabbit"],
            [("dog", 0), ("spaniel", 1), ("springer_spaniel", 2), ("cat", 3), ("rabbit", 4)],
            "Dataset enumeration: Replacing class 2 label 'dog' with alias 'springer_spaniel', as 'dog' already a base name for class 0",
        ),  # duplicate base name, with first choice subsitute already used
        (
            ["dog, spaniel", "spaniel, springer spaniel", "cat", "rabbit"],
            [("dog", 0), ("spaniel", 1), ("springer_spaniel", 1), ("cat", 2), ("rabbit", 3)],
            "Dataset enumeration: Skipping class 0 alias 'spaniel', as it is a base name for class 1",
        ),  # base name exists as alias, alias available
        (
            ["dog, spaniel", "spaniel", "cat", "rabbit"],
            [("dog", 0), ("spaniel", 1), ("cat", 2), ("rabbit", 3)],
            "Dataset enumeration: Skipping class 0 alias 'spaniel', as it is a base name for class 1",
        ),  # base name exists as alias, alias not available
        (
            ["dog, spaniel", "dog", "cat", "rabbit"],
            [("spaniel", 0), ("dog", 1), ("cat", 2), ("rabbit", 3)],
            "Dataset enumeration: Replacing class 0 label 'dog' with alias 'spaniel', as 'dog' already a base name for class 1",
        ),  # duplicate base name, current class has no alias, but existing does.
        (
            ["spaniel, dog", "labrador, dog", "cat", "rabbit"],
            [("dog", 0), ("spaniel", 0), ("labrador", 1), ("cat", 2), ("rabbit", 3)],
            "",
        ),  # duplicate aliases
        ([], [], None),  # empty labels
    ],
)
def test_create_enumerators(labels, expected, exp_log):
    with patch('axelera.app.utils.LOG') as log:
        output = utils.create_enumerators(labels)
    unique = set(output)
    assert len(unique) == len(output)  # check no duplicates
    print(output)
    print(expected)
    assert unique == set(expected)  # order doesn't matter
    if exp_log:
        log.trace.assert_any_call(exp_log)


@pytest.mark.parametrize(
    "labels",
    [
        (["dog", "dog", "cat", "rabbit"]),  # Duplicate base names
        (["dog", "dog, spaniel", "spaniel, dog"]),  # Aliases available, but cannot resolve
        (
            ["spaniel, springer spaniel", "dog, spaniel", "dog"]
        ),  # Resolution possible, but too complex for current implementation
    ],
)
def test_create_enumerators_error(labels):
    with pytest.raises(ValueError):
        utils.create_enumerators(labels)


def test_yaml_bool():
    assert yaml.yamlBool("True") == 1
    assert yaml.yamlBool("true") == 1
    assert yaml.yamlBool("TRUE") == 1
    assert yaml.yamlBool(1) == 1
    assert yaml.yamlBool(yaml.yamlBool("true")) == yaml.yamlBool("true")


@pytest.fixture
def autopatch():
    # helper for using ExitStack+patch in tests
    with contextlib.ExitStack() as s:
        _p = lambda *a, **kw: s.enter_context(patch(*a, **kw))
        _p.object = lambda *a, **kw: s.enter_context(patch.object(*a, **kw))
        _p.dict = lambda *a, **kw: s.enter_context(patch.dict(*a, **kw))
        yield _p


def _fake_ioctl(*array_args):
    def _ioctl(fileno, cmd, arg):  # unusually, ioctl mutates its arg:
        for i, a in enumerate(array_args):
            arg[i] = array_args[i]

    return _ioctl


def test_get_terminal_size_ex_ioctl_success(autopatch):
    termios = types.SimpleNamespace(TIOCGWINSZ=0x40087468)
    autopatch.object(sys.stdin, 'fileno', return_value=0)
    autopatch("fcntl.ioctl", _fake_ioctl(24, 80, 911, 399))
    autopatch.dict("sys.modules", {"termios": termios})
    sz = utils.get_terminal_size_ex()
    assert sz.lines == 24
    assert sz.columns == 80
    assert sz.width == 911
    assert sz.height == 399


def test_get_terminal_size_ex_zero_wh(autopatch):
    termios = types.SimpleNamespace(TIOCGWINSZ=0x40087468)
    autopatch.object(sys.stdin, 'fileno', return_value=0)
    autopatch("fcntl.ioctl", _fake_ioctl(24, 80, 0, 384))
    autopatch.dict("sys.modules", {"termios": termios})
    autopatch("os.get_terminal_size", return_value=os.terminal_size((80, 24)))
    sz = utils.get_terminal_size_ex()
    assert sz.lines == 24
    assert sz.columns == 80
    assert sz.width == 640
    assert sz.height == 384


def test_get_terminal_size_ex_ioctl_failure(autopatch):
    termios = types.SimpleNamespace(TIOCGWINSZ=0x40087468)
    autopatch.object(sys.stdin, 'fileno', return_value=0)
    autopatch("fcntl.ioctl", side_effect=OSError("fail ioctl"))
    autopatch.dict("sys.modules", {"termios": termios})
    autopatch("os.get_terminal_size", return_value=os.terminal_size((100, 30)))
    sz = utils.get_terminal_size_ex()
    assert sz.lines == 30
    assert sz.columns == 100
    assert sz.width == 800
    assert sz.height == 480


def test_make_paths_in_dict_portable_rewrites_only_framework_paths():
    extra_kwargs = {
        'darknet_cfg_path': '/checkout/ax_models/yolo/cfg/yolov4.cfg',
        'weight_path': '/mnt/ssd/cache/axelera/weights/YOLOv4/yolov4.weights',
        'relative_path': 'cfg/yolov4.cfg',
        'aipu_cores': 1,
    }

    utils.make_paths_in_dict_portable('/checkout', extra_kwargs)

    assert extra_kwargs == {
        'darknet_cfg_path': 'ax_models/yolo/cfg/yolov4.cfg',
        'weight_path': '/mnt/ssd/cache/axelera/weights/YOLOv4/yolov4.weights',
        'relative_path': 'cfg/yolov4.cfg',
        'aipu_cores': 1,
    }

    utils.make_paths_in_dict_absolute('/checkout', extra_kwargs)

    assert extra_kwargs == {
        'darknet_cfg_path': '/checkout/ax_models/yolo/cfg/yolov4.cfg',
        'weight_path': '/mnt/ssd/cache/axelera/weights/YOLOv4/yolov4.weights',
        'relative_path': '/checkout/cfg/yolov4.cfg',
        'aipu_cores': 1,
    }


def test_make_paths_in_dict_portable_resolves_symlinked_framework(tmp_path):
    real_framework = tmp_path / 'real-framework'
    symlinked_framework = tmp_path / 'framework'
    cfg = real_framework / 'ax_models/yolo/cfg/yolov4.cfg'
    cfg.parent.mkdir(parents=True)
    cfg.write_text('[net]')
    symlinked_framework.symlink_to(real_framework, target_is_directory=True)
    extra_kwargs = {'darknet_cfg_path': str(cfg)}

    utils.make_paths_in_dict_portable(symlinked_framework, extra_kwargs)

    assert extra_kwargs == {'darknet_cfg_path': 'ax_models/yolo/cfg/yolov4.cfg'}


def test_reroot_paths_in_dict_reads_legacy_absolute_paths(tmp_path):
    framework = tmp_path / 'framework'
    cfg = framework / 'ax_models/yolo/cfg/yolov4.cfg'
    cfg.parent.mkdir(parents=True)
    cfg.write_text('[net]')
    foreign = tmp_path / 'voyager-sdk/ax_models/yolo/cfg/yolov4.cfg'
    foreign.parent.mkdir(parents=True)
    foreign.write_text('[old net]')
    unrelated = tmp_path / 'another-checkout/README.md'
    unrelated.parent.mkdir(parents=True)
    unrelated.write_text('not a framework path')
    (framework / 'README.md').write_text('not the same file')
    extra_kwargs = {
        'darknet_cfg_path': str(foreign),
        'weight_path': '/mnt/ssd/cache/axelera/weights/YOLOv4/yolov4.weights',
        'unrelated_path': str(unrelated),
    }

    utils.reroot_paths_in_dict(framework, extra_kwargs)

    assert extra_kwargs == {
        'darknet_cfg_path': str(cfg),
        'weight_path': '/mnt/ssd/cache/axelera/weights/YOLOv4/yolov4.weights',
        'unrelated_path': str(unrelated),
    }
