# Copyright Axelera AI, 2026
'''The device log: one axelera.runtime logger per device, shared by the tracers that read it.

The tracers used to run `axtrace --alog N` / `axtrace --slog` subprocesses and threw away every
line that was not a latency or temperature measurement. Those lines are usually device warnings
and errors, so the device log tracer (inference.py --show-device-log, on by default) shows them.
'''
from __future__ import annotations

import logging
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from axelera import types
from axelera.app import config, device_manager, inf_tracers, network
from axelera.app.pipe import manager as pipe_manager

INFO = 3  # axelera.runtime.axruntime.LogLevel.INFO: what the runtime reports for every line


class FakeContext:
    '''Records the axelera.runtime.Context device log calls; `emit` plays the firmware.'''

    def __init__(self, sources=('sysctrl', 'aicore0', 'aicore1', 'aicore2', 'aicore3')):
        self.calls = []
        self.loggers = {}
        self._sources = list(sources)

    def device_list_log_text_sources(self, device):
        return list(self._sources)

    def device_set_log_level(self, device, source, level):
        self.calls.append(('set_level', device.name, source, level))

    def device_clear_log(self, device, source):
        self.calls.append(('clear', device.name, source))

    def device_start_logger(self, device, sources, logger):
        self.calls.append(('start', device.name, sorted(sources)))
        self.loggers[device.name] = logger

    def device_stop_logger(self, device):
        self.calls.append(('stop', device.name))
        self.loggers.pop(device.name)

    def emit(self, device, level, source, msg):
        self.loggers[device](level, source, msg)


def _devices(n=1):
    return [SimpleNamespace(name=f'metis-0:{i + 1}:0') for i in range(n)]


def _model_infos():
    mis = network.ModelInfos()
    mi = types.ModelInfo('squeezenet', 'Classification', [3, 224, 224])
    mi.manifest = Mock()
    mi.manifest.input_shapes = [[1, 3, 224, 224]]
    mis.add_model(mi, '/path/to/manifest.json')
    return mis


def _init(tracer, devices, frequency=600):
    tracer.initialize_models(
        _model_infos(), config.Board.pcie, {0: frequency}, [d.name for d in devices]
    )
    return tracer


def _start(ctx, devices, *tracers):
    log = device_manager.DeviceLog(ctx, devices, [t.device_log_reader for t in tracers])
    log.start()
    return log


def test_one_logger_per_device_with_the_sources_of_every_reader():
    ctx, devices = FakeContext(), _devices(2)
    aipu = _init(inf_tracers.AipuTracer(1), devices)
    temp = _init(inf_tracers.CoreTempTracer(), devices)
    _start(ctx, devices, aipu, temp)
    starts = [c for c in ctx.calls if c[0] == 'start']
    assert starts == [
        ('start', 'metis-0:1:0', ['aicore0', 'sysctrl']),
        ('start', 'metis-0:2:0', ['aicore0', 'sysctrl']),
    ]


def test_levels_are_set_and_buffers_cleared_before_the_logger_starts():
    '''The buffer holds old messages (boot log); --clear-buffer used to drop them.'''
    ctx, devices = FakeContext(), _devices()
    aipu = _init(inf_tracers.AipuTracer(1), devices)
    temp = _init(inf_tracers.CoreTempTracer(), devices)
    _start(ctx, devices, aipu, temp)
    d = 'metis-0:1:0'
    assert ctx.calls == [
        ('set_level', d, 'aicore0', 'wrn'),
        ('set_level', d, 'sysctrl', 'err'),
        ('set_level', d, 'sysctrl', 'inf:collector'),
        ('clear', d, 'aicore0'),
        ('clear', d, 'sysctrl'),
        ('start', d, ['aicore0', 'sysctrl']),
    ]


def test_stop_stops_the_logger_then_restores_the_levels():
    ctx, devices = FakeContext(), _devices()
    aipu = _init(inf_tracers.AipuTracer(1), devices)
    temp = _init(inf_tracers.CoreTempTracer(), devices)
    log = _start(ctx, devices, aipu, temp)
    ctx.calls.clear()
    log.stop()
    d = 'metis-0:1:0'
    assert ctx.calls == [
        ('stop', d),
        ('set_level', d, 'aicore0', 'err'),
        ('set_level', d, 'sysctrl', 'err'),
    ]
    calls = len(ctx.calls)
    log.stop()  # idempotent
    assert len(ctx.calls) == calls


def test_sources_and_levels_the_device_does_not_have_are_skipped():
    '''inference.py asks for 8 cores by default; a Metis PCIe card has aicore0-3, and the
    runtime rejects the whole source list if one is unknown (found on a Metis PCIe card).'''
    ctx, devices = FakeContext(sources=('sysctrl', 'aicore0', 'aicore1')), _devices()
    aipu = _init(inf_tracers.AipuTracer(4), devices)
    temp = _init(inf_tracers.CoreTempTracer(), devices)
    log = _start(ctx, devices, aipu, temp)
    d = 'metis-0:1:0'
    assert ('start', d, ['aicore0', 'aicore1', 'sysctrl']) in ctx.calls
    assert ('set_level', d, 'aicore2', 'wrn') not in ctx.calls
    assert ('clear', d, 'aicore3') not in ctx.calls
    ctx.calls.clear()
    log.stop()
    assert ctx.calls == [
        ('stop', d),
        ('set_level', d, 'aicore0', 'err'),
        ('set_level', d, 'aicore1', 'err'),
        ('set_level', d, 'sysctrl', 'err'),
    ]


@pytest.mark.parametrize('slog_level', ['wrn', 'dbg'])
def test_core_temp_tracer_keeps_the_configured_sysctrl_level(monkeypatch, slog_level):
    '''It used to reset sysctrl to err, which hid AXELERA_SLOG_LEVEL=wrn warnings from the device
    log and left err behind after the run.'''
    monkeypatch.setenv('AXELERA_SLOG_LEVEL', slog_level)
    ctx, devices = FakeContext(), _devices()
    temp = _init(inf_tracers.CoreTempTracer(), devices)
    log = _start(ctx, devices, temp)
    d = 'metis-0:1:0'
    assert [c for c in ctx.calls if c[0] == 'set_level'] == [
        ('set_level', d, 'sysctrl', slog_level),
        ('set_level', d, 'sysctrl', 'inf:collector'),
    ]
    ctx.calls.clear()
    log.stop()
    assert ctx.calls == [('stop', d), ('set_level', d, 'sysctrl', slog_level)]


def test_core_temp_tracer_uses_err_when_the_slog_level_is_left_to_the_firmware(monkeypatch):
    monkeypatch.setenv('AXELERA_SLOG_LEVEL', '')
    temp = inf_tracers.CoreTempTracer()
    assert temp.device_log_levels() == [('sysctrl', 'err'), ('sysctrl', 'inf:collector')]
    assert temp.device_log_restore_levels() == [('sysctrl', 'err')]


def test_lines_are_labelled_with_the_device_that_logged_them(caplog):
    '''Every pipeline of a stream calls initialize_models on the shared tracers, so the tracer
    remembers the last pipeline's devices, while the first pipeline's logger reads.'''
    ctx = FakeContext()
    shown = inf_tracers.DeviceLogTracer()
    _init(shown, _devices(1))
    _init(shown, [SimpleNamespace(name='metis-0:2:0')])  # the second pipeline
    _start(ctx, _devices(1), shown)
    with caplog.at_level(logging.WARNING):
        ctx.emit('metis-0:1:0', INFO, 'sysctrl', '<err> logger: Unknown log source\n')
    assert [r.getMessage() for r in caplog.records] == [
        'metis-0:1:0 sysctrl: <err> logger: Unknown log source'
    ]


def test_aipu_tracer_measures_megakernel_lines_from_the_device_log():
    ctx, devices = FakeContext(), _devices()
    aipu = _init(inf_tracers.AipuTracer(1), devices, frequency=600)
    _start(ctx, devices, aipu)
    for cycles in (600000, 500000, 10000000):
        ctx.emit('metis-0:1:0', INFO, 'aicore0', f'[B] Megakernel took {cycles} cycles\n')
    assert round(aipu.get_metrics()[0].value) == 1000


def test_aipu_tracer_reads_every_line_of_a_multi_line_message():
    ctx, devices = FakeContext(), _devices()
    aipu = _init(inf_tracers.AipuTracer(1), devices, frequency=600)
    _start(ctx, devices, aipu)
    ctx.emit(
        'metis-0:1:0',
        INFO,
        'aicore0',
        '[B] Megakernel took 300000 cycles\n[B] Megakernel took 300000 cycles\n',
    )
    assert round(aipu.get_metrics()[0].value) == 2000


def test_aipu_tracer_ignores_cores_it_did_not_ask_for():
    ctx, devices = FakeContext(), _devices()
    aipu = _init(inf_tracers.AipuTracer(1), devices)
    _start(ctx, devices, aipu)
    assert not aipu.device_log_reader.on_device_log(
        'metis-0:1:0', INFO, 'aicore3', '[B] Megakernel took 300000 cycles'
    )
    assert aipu.get_metrics() == []


def test_core_temp_tracer_reads_temperatures_from_the_device_log():
    ctx, devices = FakeContext(), _devices()
    temp = _init(inf_tracers.CoreTempTracer(), devices)
    _start(ctx, devices, temp)
    ctx.emit(
        'metis-0:1:0',
        INFO,
        'sysctrl',
        '[11:02:39.623,382] <inf> collector: core_temps=[41,43,42,40]\n',
    )
    assert temp.get_metrics()[0].value == 43.0


def test_unclaimed_warnings_and_errors_are_shown(caplog):
    '''The runtime reports every text line at INFO, real errors included (seen on a Metis
    PCIe card), so the severity comes from the line itself.'''
    ctx, devices = FakeContext(), _devices()
    aipu = _init(inf_tracers.AipuTracer(1), devices)
    shown = _init(inf_tracers.DeviceLogTracer(), devices)
    _start(ctx, devices, aipu, shown)
    with caplog.at_level(logging.WARNING):
        ctx.emit('metis-0:1:0', INFO, 'aicore0', '[B] Megakernel took 300000 cycles\n')
        ctx.emit(
            'metis-0:1:0',
            INFO,
            'sysctrl',
            '[11:25:28.828,826] <err> axe_board_comm: Unknown opcode: 0x08\n'
            '[11:25:29.100,000] <wrn> pcie: link retrained\n',
        )
        ctx.emit('metis-0:1:0', INFO, 'aicore0', '[B] L2 parity error at 0x1000\n')
    assert [r.getMessage() for r in caplog.records] == [
        'metis-0:1:0 sysctrl: [11:25:28.828,826] <err> axe_board_comm: Unknown opcode: 0x08',
        'metis-0:1:0 sysctrl: [11:25:29.100,000] <wrn> pcie: link retrained',
        'metis-0:1:0 aicore0: [B] L2 parity error at 0x1000',
    ]
    assert all(r.levelno == logging.WARNING for r in caplog.records)


@pytest.mark.parametrize(
    'source, line',
    [
        ('sysctrl', '[11:12:20.192,077] <inf> collector: core_temps=[40,40,40,39,40]'),
        ('sysctrl', '[11:02:39.623,474] <inf> app: Start pcie check thread 0xa011c0'),
        ('sysctrl', '[11:02:39.623,474] <dbg> app: tick'),
        ('aicore0', '[M] kernel_function 3858260 cycles'),
        ('aicore1', '[M] __tvm_main__ 300123 cycles'),
        ('aicore2', '[B] Megakernel took 3884761 cycles'),
        ('aicore3', '[B] Megakernel  took 600000 cycles'),
        ('aicore0', '[B] Megakernel executed (0)'),
        ('aicore0', '[B] Enter supervisor mode'),
        ('aicore0', ''),
    ],
)
def test_routine_lines_are_not_shown(caplog, source, line):
    '''What a Metis PCIe card logs on every inference, and the temperature collector.'''
    ctx, devices = FakeContext(), _devices()
    shown = _init(inf_tracers.DeviceLogTracer(), devices)
    _start(ctx, devices, shown)
    with caplog.at_level(logging.DEBUG):
        ctx.emit('metis-0:1:0', INFO, source, line + '\n')
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_device_log_tracer_listens_to_sysctrl_and_every_ai_core():
    ctx, devices = (
        FakeContext(sources=('sysctrl', 'aicore0', 'aicore1', 'sysctrl_trace')),
        _devices(),
    )
    shown = _init(inf_tracers.DeviceLogTracer(), devices)
    _start(ctx, devices, shown)
    assert ('start', 'metis-0:1:0', ['aicore0', 'aicore1', 'sysctrl']) in ctx.calls


def test_unclaimed_lines_are_dropped_without_the_device_log_tracer(caplog):
    '''--no-show-device-log: the old behaviour.'''
    ctx, devices = FakeContext(), _devices()
    aipu = _init(inf_tracers.AipuTracer(1), devices)
    _start(ctx, devices, aipu)
    with caplog.at_level(logging.WARNING):
        ctx.emit('metis-0:1:0', INFO, 'aicore0', '[B] L2 parity error\n')
    assert not caplog.records


def test_the_catch_all_reader_goes_last_whatever_the_tracer_order(caplog):
    ctx, devices = FakeContext(), _devices()
    aipu = _init(inf_tracers.AipuTracer(1), devices)
    shown = _init(inf_tracers.DeviceLogTracer(), devices)
    _start(ctx, devices, shown, aipu)
    with caplog.at_level(logging.WARNING):
        ctx.emit('metis-0:1:0', INFO, 'aicore0', '[B] Megakernel took 300000 cycles\n')
    assert not caplog.records
    assert aipu.get_metrics()


def test_device_log_tracer_has_no_metrics():
    assert inf_tracers.DeviceLogTracer().get_metrics() == []


def test_threaded_adapter_exposes_the_wrapped_reader():
    aipu = inf_tracers.AipuTracer(1)
    assert inf_tracers._ThreadedTracerAdapter(aipu).device_log_reader is aipu
    assert inf_tracers.CpuTracer().device_log_reader is None


def test_a_runtime_without_the_logger_api_is_not_fatal(caplog):
    ctx, devices = FakeContext(), _devices()
    ctx.device_start_logger = Mock(side_effect=AttributeError('no device_start_logger'))
    aipu = _init(inf_tracers.AipuTracer(1), devices)
    shown = _init(inf_tracers.DeviceLogTracer(), devices)
    log = device_manager.DeviceLog(ctx, devices, [aipu, shown])
    with caplog.at_level(logging.WARNING):
        log.start()
    assert 'device log' in caplog.text
    assert ctx.calls[-1] == ('set_level', 'metis-0:1:0', 'aicore0', 'err'), 'levels restored'
    calls = len(ctx.calls)
    log.stop()
    assert len(ctx.calls) == calls, 'nothing was started, so nothing to stop'


@pytest.mark.parametrize(
    'source, line',
    [
        ('aicore0', '[E] DMA timeout after 100000 cycles'),
        ('aicore1', '[B] Megakernel took too long: 9000000 cycles'),
        ('sysctrl', '*** Booting Zephyr OS ***'),
    ],
)
def test_other_lines_are_shown(caplog, source, line):
    ctx, devices = FakeContext(), _devices()
    shown = _init(inf_tracers.DeviceLogTracer(), devices)
    _start(ctx, devices, shown)
    with caplog.at_level(logging.WARNING):
        ctx.emit('metis-0:1:0', INFO, source, line + '\n')
    assert [r.getMessage() for r in caplog.records] == [f'metis-0:1:0 {source}: {line}']


# --- the device manager owns the logger -------------------------------------------------


@pytest.fixture(autouse=True)
def _reset_list_devices_cache():
    device_manager._list_devices._cache = None


@pytest.fixture(autouse=True)
def _board_capabilities(monkeypatch):
    '''A DeviceInfo asks the runtime for its board capabilities: answer as a Metis PCIe board
    does (see test_axelera_device_manager._mock_device_board_capabilities).'''
    from axelera import runtime

    caps = runtime.axruntime.BoardCapability
    metis = caps.BOARD_CONTROLLER_LINK | caps.HOST_MVM_LIMIT | caps.SW_THROTTLING
    monkeypatch.setattr(runtime.axruntime, 'device_board_capabilities', lambda ctx, info: metis)


def _mock_runtime_with(ctx, name='metis-0:1:0'):
    from axelera import runtime

    pcie = runtime.axruntime.BoardType.OMEGA_PCIE
    device = runtime.axruntime.DeviceInfo(name.encode(), 4, 0, 0, b'', pcie, b'', 0)
    # As in test_axelera_device_manager.mock_runtime: a context is what makes
    # `board_capabilities` answer, as `list_devices` does.
    ctx._obj = object()
    ctx.list_devices = Mock(return_value=[runtime.DeviceInfo(device, context=ctx)])
    ctx.release = Mock()
    return patch.object(runtime, 'Context', return_value=ctx)


def test_device_manager_runs_the_device_log_for_the_reader_tracers():
    ctx = FakeContext()
    with _mock_runtime_with(ctx):
        dm = device_manager.create_device_manager('gst')
        shown = inf_tracers.DeviceLogTracer()
        cpu = inf_tracers.CpuTracer()
        dm.start_device_log([cpu, inf_tracers._ThreadedTracerAdapter(shown)])
        assert list(ctx.loggers) == ['metis-0:1:0']
        dm.stop_device_log()
        assert ctx.loggers == {}
        dm.release()


def test_device_manager_starts_no_logger_without_readers():
    ctx = FakeContext()
    with _mock_runtime_with(ctx):
        dm = device_manager.create_device_manager('gst')
        dm.start_device_log([inf_tracers.CpuTracer()])
        dm.release()
    assert not [c for c in ctx.calls if c[0] == 'start']


def test_device_manager_accepts_tracers_that_do_not_derive_from_tracer():
    '''create_inference_stream takes any object with the tracer methods.'''

    class DuckTracer:
        def get_metrics(self):
            return []

    ctx = FakeContext()
    with _mock_runtime_with(ctx):
        with device_manager.create_device_manager('gst') as dm:
            dm.start_device_log([DuckTracer(), inf_tracers.DeviceLogTracer()])
            assert list(ctx.loggers) == ['metis-0:1:0']


def test_two_pipelines_sharing_tracers_run_one_device_log(caplog):
    '''InferenceStream hands the same tracers to every pipeline, and each pipeline has its
    own device manager: only the first may read the log for them, and the second must not
    change the levels the first relies on.'''
    ctx1, ctx2 = FakeContext(), FakeContext()
    temp = inf_tracers._ThreadedTracerAdapter(inf_tracers.CoreTempTracer())
    shown = inf_tracers.DeviceLogTracer()
    with _mock_runtime_with(ctx1):
        dm1 = device_manager.create_device_manager('gst')
    device_manager._list_devices._cache = None
    with _mock_runtime_with(ctx2):
        dm2 = device_manager.create_device_manager('gst')
    dm1.start_device_log([temp, shown])
    opened = len(ctx2.calls)  # the sysctrl level set when the device was opened
    dm2.start_device_log([temp, shown])
    assert list(ctx1.loggers) == ['metis-0:1:0']
    assert len(ctx2.calls) == opened, 'the second pipeline leaves the device log alone'
    with caplog.at_level(logging.WARNING):
        ctx1.emit('metis-0:1:0', INFO, 'sysctrl', '<err> logger: Unknown log source\n')
    assert len(caplog.records) == 1, 'shown once'
    dm2.stop_device_log()
    assert ctx1.calls[-1][0] == 'start', 'stopping the second pipeline does not touch the first'
    dm1.stop_device_log()
    dm2.start_device_log([temp, shown])
    assert list(ctx2.loggers) == ['metis-0:1:0'], 'free again once the first stopped'
    dm2.release()
    dm1.release()


def _two_pipelines_on_two_devices(*tracers):
    '''Two pipelines of one stream, each with its own device manager and device.'''
    ctx1, ctx2 = FakeContext(), FakeContext()
    with _mock_runtime_with(ctx1, 'metis-0:1:0'):
        dm1 = device_manager.create_device_manager('gst')
    device_manager._list_devices._cache = None
    with _mock_runtime_with(ctx2, 'metis-0:2:0'):
        dm2 = device_manager.create_device_manager('gst')
    for dm in (dm1, dm2):
        for t in tracers:
            t.initialize_models(
                _model_infos(), config.Board.pcie, {0: 600}, [d.name for d in dm.devices]
            )
        dm.start_device_log(list(tracers))
    return ctx1, ctx2, dm1, dm2


def test_two_pipelines_on_two_devices_each_read_their_device(caplog):
    '''Found in review: keyed on the reader alone, the second device got no logger.'''
    shown = inf_tracers.DeviceLogTracer()
    ctx1, ctx2, dm1, dm2 = _two_pipelines_on_two_devices(shown)
    assert list(ctx1.loggers) == ['metis-0:1:0']
    assert list(ctx2.loggers) == ['metis-0:2:0']
    with caplog.at_level(logging.WARNING):
        ctx1.emit('metis-0:1:0', INFO, 'sysctrl', '<err> one\n')
        ctx2.emit('metis-0:2:0', INFO, 'sysctrl', '<err> two\n')
    assert [r.getMessage() for r in caplog.records] == [
        'metis-0:1:0 sysctrl: <err> one',
        'metis-0:2:0 sysctrl: <err> two',
    ]
    dm1.release()
    dm2.release()


def test_core_temp_tracer_keeps_each_device_apart():
    '''Both device managers number their device 0, so the state is keyed by name.'''
    temp = inf_tracers.CoreTempTracer()
    ctx1, ctx2, dm1, dm2 = _two_pipelines_on_two_devices(temp)
    ctx1.emit('metis-0:1:0', INFO, 'sysctrl', '[t] <inf> collector: core_temps=[50,51]\n')
    ctx2.emit('metis-0:2:0', INFO, 'sysctrl', '[t] <inf> collector: core_temps=[40,41]\n')
    with patch.object(inf_tracers.LOG, 'isEnabledFor', return_value=True):
        metrics = {m.key: m.value for m in temp.get_metrics()}
    assert metrics['__core_temp__'] == 51
    assert metrics['__core_d0_1_temp__'] == 51
    assert metrics['__core_d1_1_temp__'] == 41
    dm1.release()
    dm2.release()


def test_aipu_tracer_keeps_each_device_apart():
    aipu = inf_tracers.AipuTracer(1)
    ctx1, ctx2, dm1, dm2 = _two_pipelines_on_two_devices(aipu)
    ctx1.emit('metis-0:1:0', INFO, 'aicore0', '[B] Megakernel took 600000 cycles\n')
    ctx2.emit('metis-0:2:0', INFO, 'aicore0', '[B] Megakernel took 300000 cycles\n')
    with patch.object(inf_tracers.LOG, 'isEnabledFor', return_value=True):
        metrics = {m.key: round(m.value) for m in aipu.get_metrics()}
    assert metrics['__device_d0_0_fps__'] == 1000
    assert metrics['__device_d1_0_fps__'] == 2000
    dm1.release()
    dm2.release()


def test_a_pipeline_that_ends_on_its_own_stops_its_device_log_at_exit():
    '''Found in review: a pipeline that ends on its own (a file source, --frames) never reaches
    stop_pipe, so the logger ran into interpreter teardown, where a late line can abort the
    process. atexit runs before Python finalizes.'''
    ctx = FakeContext()
    shown = inf_tracers.DeviceLogTracer()
    with patch('atexit.register') as register, patch('atexit.unregister'):
        with _mock_runtime_with(ctx):
            dm = device_manager.create_device_manager('gst')
        dm.start_device_log([shown])
        assert list(ctx.loggers) == ['metis-0:1:0']
        (at_exit,), _ = register.call_args
        at_exit()  # what the interpreter does at exit
    assert ctx.loggers == {}
    assert not [k for k in device_manager._readers_in_use if k[0] == id(shown)], 'keys freed'


def test_stopping_the_device_log_removes_the_exit_hook():
    ctx = FakeContext()
    with patch('atexit.register') as register, patch('atexit.unregister') as unregister:
        with _mock_runtime_with(ctx):
            dm = device_manager.create_device_manager('gst')
        dm.start_device_log([inf_tracers.DeviceLogTracer()])
        dm.stop_device_log()
    (registered,), _ = register.call_args
    assert unregister.call_args.args == (registered,)


def test_no_exit_hook_without_a_device_log():
    ctx = FakeContext()
    with patch('atexit.register') as register, patch('atexit.unregister'):
        with _mock_runtime_with(ctx):
            dm = device_manager.create_device_manager('gst')
        dm.start_device_log([inf_tracers.CpuTracer()])
    register.assert_not_called()


def test_device_manager_release_stops_a_running_device_log():
    ctx = FakeContext()
    with _mock_runtime_with(ctx):
        with device_manager.create_device_manager('gst') as dm:
            dm.start_device_log([inf_tracers.DeviceLogTracer()])
        assert ctx.loggers == {}
        ctx.release.assert_called_once()


def test_null_device_manager_device_log_is_a_no_op():
    dm = device_manager.create_device_manager('torch')
    dm.start_device_log([inf_tracers.DeviceLogTracer()])
    dm.stop_device_log()


# --- the pipe manager starts it with the tracers and stops it before them -------------


def test_pipe_manager_runs_the_device_log_around_the_pipeline():
    calls = []
    pm = object.__new__(pipe_manager.PipeManager)
    tracer = Mock(
        start_monitoring=lambda: calls.append('tracer start'),
        stop_monitoring=lambda: calls.append('tracer stop'),
    )
    pm.tracers = [tracer]
    pm._device_man = Mock(
        start_device_log=lambda tracers: calls.append(('log start', tracers)),
        stop_device_log=lambda: calls.append('log stop'),
        release=lambda: calls.append('release'),
    )
    pm._pipeline = Mock(
        run=lambda: calls.append('run'),
        stop=lambda: calls.append('pipeline stop'),
    )
    with patch.object(time, 'sleep'):
        pm.run_pipe()
        pm.stop_pipe()
    assert calls == [
        'tracer start',
        ('log start', [tracer]),
        'run',
        'log stop',
        'tracer stop',
        'pipeline stop',
        'release',
    ]


def test_two_pipelines_on_two_devices_through_the_pipe_manager(caplog):
    '''A stream with two pipelines on two cards: each pipeline reads its own card's log for
    the shared tracers, and stopping one pipeline leaves the other's log running.'''
    temp = inf_tracers._ThreadedTracerAdapter(inf_tracers.CoreTempTracer())
    shown = inf_tracers.DeviceLogTracer()
    tracers = [temp, shown]
    ctxs, pms = [], []
    for name in ('metis-0:1:0', 'metis-0:2:0'):
        ctx = FakeContext()
        device_manager._list_devices._cache = None
        with _mock_runtime_with(ctx, name):
            dm = device_manager.create_device_manager('gst')
        for t in tracers:
            t.initialize_models(_model_infos(), config.Board.pcie, {0: 600}, [name])
        pm = object.__new__(pipe_manager.PipeManager)
        pm.tracers, pm._device_man, pm._pipeline = tracers, dm, Mock()
        ctxs.append(ctx)
        pms.append(pm)
    with patch.object(time, 'sleep'):
        for pm in pms:
            pm.run_pipe()
        assert [list(c.loggers) for c in ctxs] == [['metis-0:1:0'], ['metis-0:2:0']]
        with caplog.at_level(logging.WARNING):
            ctxs[0].emit('metis-0:1:0', INFO, 'sysctrl', '<err> one\n')
            ctxs[1].emit('metis-0:2:0', INFO, 'sysctrl', '<err> two\n')
            ctxs[1].emit('metis-0:2:0', INFO, 'sysctrl', '[t] <inf> collector: core_temps=[61]\n')
        assert [r.getMessage() for r in caplog.records] == [
            'metis-0:1:0 sysctrl: <err> one',
            'metis-0:2:0 sysctrl: <err> two',
        ]
        pms[0].stop_pipe()
        assert ctxs[0].loggers == {}
        assert list(ctxs[1].loggers) == ['metis-0:2:0'], 'the other pipeline keeps reading'
        pms[1].stop_pipe()
    assert ctxs[1].loggers == {}
    assert temp.get_metrics()[0].value == 61.0


# --- inference.py --show-device-log -----------------------------------------------------


@pytest.fixture
def aipu_board(monkeypatch):
    monkeypatch.delenv('AXELERA_INFERENCE_MOCK', raising=False)
    with patch.object(device_manager, 'detect_board_type', return_value=config.Board.pcie):
        yield


def _requested(show_device_log):
    args = SimpleNamespace(
        show_temp=False,
        show_device_fps=False,
        show_host_fps=False,
        show_cpu_usage=False,
        show_system_fps=False,
        show_inference_rate=False,
        show_latency=False,
        show_device_log=show_device_log,
        aipu_cores=4,
        pipe='gst',
    )
    return inf_tracers.create_tracers_from_args(args)


def test_show_device_log_creates_the_device_log_tracer(aipu_board):
    (tracer,) = _requested(True)
    assert isinstance(tracer.device_log_reader, inf_tracers.DeviceLogTracer)


def test_no_show_device_log_creates_no_device_log_tracer(aipu_board):
    assert _requested(False) == []


def test_device_log_is_a_named_tracer_for_create_tracers(aipu_board):
    (tracer,) = inf_tracers.create_tracers('device_log', pipe_type='gst')
    assert isinstance(tracer.device_log_reader, inf_tracers.DeviceLogTracer)


def test_a_namespace_without_show_device_log_creates_no_device_log_tracer(aipu_board):
    '''create_tracers_from_args is public; older argument parsers have no such option.'''
    args = SimpleNamespace(
        show_temp=False,
        show_device_fps=False,
        show_host_fps=False,
        show_cpu_usage=False,
        show_system_fps=False,
        show_inference_rate=False,
        show_latency=False,
        aipu_cores=4,
        pipe='gst',
    )
    assert inf_tracers.create_tracers_from_args(args) == []
