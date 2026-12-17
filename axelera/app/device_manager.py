# Copyright Axelera AI, 2024
# Utility functions used by the Voyager SDK
from __future__ import annotations

import abc
import atexit
import os
import sys
import threading
import time
from typing import TYPE_CHECKING, Any

from . import config, logging_utils, network, utils

if TYPE_CHECKING:
    from axelera import runtime

    from . import inf_tracers, logging_utils, network, utils

    Tracers = list[inf_tracers.Tracer]

LOG = logging_utils.getLogger(__name__)


class DeviceManager(abc.ABC):
    """Handle aipu device configuration and own the device.

    Create a device manager using :func:`create_device_manager` and use it as a context manager
    or ensure you release the device using :meth:`release` when you are done with it.
    """

    @abc.abstractmethod
    def configure_boards_and_tracers(self, nn: network.AxNetwork, tracers: Tracers) -> Tracers:
        '''Configure the boards and tracers based on the model_infos board type'''

    @abc.abstractmethod
    def release(self) -> None:
        '''Release any resources held by the device manager'''

    @abc.abstractmethod
    def get_board_type(self) -> config.Board:
        '''Get the board type of the (first) device.'''

    def start_device_log(self, tracers: Tracers) -> None:
        '''Start reading the device log for the tracers that read it.'''

    def stop_device_log(self) -> None:
        '''Stop reading the device log, and restore the log levels the tracers changed.'''

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.release()


class _NullDeviceManager(DeviceManager):
    def configure_boards_and_tracers(self, nn, tracers):
        return tracers

    def release(self) -> None:
        pass

    def get_board_type(self) -> config.Board:
        return config.Board.none

    @property
    def devices(self):
        return []


def _device_index(devices, sel):
    try:
        x = int(sel)
        if x < 0 or x >= len(devices):
            raise ValueError(f"Device selector {sel} out of range")
        return x
    except ValueError:
        matching = [idx for idx, d in enumerate(devices) if d.name == sel]
        if not matching:
            raise ValueError(f"No device found matching {sel}")
        return matching[0]


def _select_devices(available, selector):
    if selector:
        indexes = [_device_index(available, s) for s in selector.split(',')]
        devices = [available[i] for i in indexes]
        if not devices:
            raise RuntimeError(f"No devices found matching {selector}")
    else:
        devices = available
    verb = 'Selected' if selector else 'Using'
    names = ', '.join(d.name for d in devices)
    devices_s = 's' if len(devices) > 1 else ''
    deselected = len(available) - len(devices)
    deselected_s = '' if deselected == 1 else 's'
    deselected = f" (deselected {deselected} other device{deselected_s})" if deselected else ''
    log = LOG.info if deselected else LOG.debug
    log(f"{verb} device{devices_s} {names}{deselected}")
    return devices


def _human_readable(key, value):
    if key.startswith('mvm_utilisation_core_') and type(value) in (int, float):
        return f"{value}%"
    if key.startswith('clock_profile_core_') and type(value) is int:
        if value >= 1000:
            return f"{value/1000}GHz"
        return f"{value}MHz"
    return value


def _list_devices(ctx):
    if _list_devices._cache is None:
        devices = ctx.list_devices()
        # The list outlives this context: a later device manager (detect_board_type
        # first, then the pipeline's) gets these same objects with its own
        # context, after this one is released. A DeviceInfo answers
        # board_capabilities by querying the runtime through the context that
        # listed it, and caches the answer, so read it now while that context
        # is alive rather than through a released one later.
        for device in devices:
            device.board_capabilities
        _list_devices._cache = devices
    return _list_devices._cache


_list_devices._cache = None


# (reader, device name) pairs a running DeviceLog reads for. InferenceStream hands the same
# tracers to every pipeline and each pipeline has its own device manager: a device shared by
# two pipelines is read once for a reader, and each pipeline's own devices are read for it.
_readers_in_use: set[tuple[int, str]] = set()
_readers_lock = threading.Lock()


class DeviceLog:
    '''One `axelera.runtime` device logger per device, shared by the tracers that read it.

    The runtime allows one logger per device and Context, so the AI core tracer, the
    temperature tracer and the device log tracer cannot each start their own. Each line is
    offered to the readers in turn until one claims it; catch-all readers go last.
    '''

    def __init__(self, context, devices, readers):
        self._context = context
        self._devices = list(devices)
        self._readers = sorted(readers, key=lambda r: r.catch_all)
        self._started = []
        self._available: dict[str, set[str]] = {}

    def start(self) -> None:
        for device in self._devices:
            try:
                self._start(device)
            except Exception as e:
                # Broad: the runtime maps each result code onto its own exception type, and an
                # older runtime has no logger API at all.
                LOG.warning(f"Could not read the device log of {device.name}: {e}")
                self._restore_levels(device)

    def _start(self, device) -> None:
        # Only what the device has: the runtime rejects the whole list for one unknown source,
        # and inference.py asks for 8 cores by default whatever the device has.
        available = self._available[device.name] = set(
            self._context.device_list_log_text_sources(device)
        )
        wanted = {s for r in self._readers for s in r.device_log_sources(sorted(available))}
        sources = sorted(wanted & available)
        if not sources:
            return
        for r in self._readers:
            for source, level in r.device_log_levels():
                if source in available:
                    self._context.device_set_log_level(device, source, level)
        for source in sources:
            # The buffer still holds old messages, the boot log for example.
            self._context.device_clear_log(device, source)
        self._context.device_start_logger(device, sources, self._callback(device.name))
        self._started.append(device)

    def _callback(self, name):
        def on_message(level, source, msg):
            if not isinstance(msg, str):
                return
            for line in msg.splitlines():
                for r in self._readers:
                    if r.on_device_log(name, level, source, line):
                        break

        return on_message

    def stop(self) -> None:
        started, self._started = self._started, []
        for device in started:
            try:
                self._context.device_stop_logger(device)
            except Exception as e:
                LOG.warning(f"Could not stop reading the device log of {device.name}: {e}")
            self._restore_levels(device)

    def _restore_levels(self, device) -> None:
        available = self._available.get(device.name, set())
        try:
            for r in self._readers:
                for source, level in r.device_log_restore_levels():
                    if source in available:
                        self._context.device_set_log_level(device, source, level)
        except Exception as e:
            LOG.warning(f"Could not restore the device log levels of {device.name}: {e}")


class _AipuDeviceManager(DeviceManager):
    def __init__(self, override_board=config.Board.none, device_selector: str = ''):
        # Imported here rather than at module scope so that a machine with no
        # runtime installed - a compile-only install, axelera-devkit without
        # axelera-rt - can still import this module and compile. Everything
        # below this point needs a device anyway.
        from axelera import runtime

        self.context = runtime.Context()
        self._device_logs: list[tuple[DeviceLog, list[tuple[int, str]]]] = []
        if os.environ.get('AXELERA_ENABLE_AUTOMATIC_REPORTS') == '1':
            try:
                if not runtime.activate_error_reporter():
                    LOG.warning('Failed to activate automatic error reporting')
            except (AttributeError, OSError) as e:
                LOG.warning(f'Automatic error reporting is unavailable: {e}')
        try:
            devices = _list_devices(self.context)
            if not devices:
                raise RuntimeError("No devices found")
        except RuntimeError as e:
            if override_board == config.Board.none:
                raise
            LOG.info(f"Failed to detect device: {e}")
            self.devices = []
            self.board = override_board
        else:
            self.devices = _select_devices(devices, device_selector)
            b = _board_type_as_board(self.devices[0].board_type, self.devices[0].name)
            self.board = b if override_board == config.Board.none else override_board
        self._set_device_log_level()

    def _set_device_log_level(self) -> None:
        '''Quieten the device sysctrl log (see AXELERA_SLOG_LEVEL, default err).

        The firmware default is verbose, and shipping that log off the device costs enough
        host CPU to starve the host-side pipeline: the device keeps reporting full fps while
        end-to-end throughput collapses.
        '''
        if not (level := config.env.slog_level):
            return
        for device in self.devices:
            try:
                self.context.device_set_log_level(device, 'sysctrl', level)
            except Exception as e:
                # Broad: the runtime maps each result code onto its own exception type.
                LOG.warning(f"Could not set {device.name} sysctrl log level to {level}: {e}")

    def _configure_boards(self, nn) -> dict[int, int]:
        dl_tasks = [task for task in nn.tasks if task.is_dl_task]
        if bool(self.devices) and not _host_can_set_mvm_limit(self.devices[0]):
            # The firmware's power control loop owns the clock and MVM settings on
            # this board (today: Europa boards with the active power control loop);
            # no per-core or per-model configuration is wanted from the host side.
            # The tracers still need each core's clock to turn cycles into fps.
            # Tasks take consecutive cores from 0 (as in the loop below), so the
            # total core count is the exclusive end index of the cores in use.
            last = sum(task.aipu_cores for task in dl_tasks)
            return _get_core_clocks(self.context, self.devices[0], 0, last)
        core_index = 0
        last = 0
        configures = {}
        # For a chipdown board, leave that board's clock and MVM limit as they are
        # (AXELERA_CONFIGURE_BOARD can still set them explicitly)
        keep_board_settings = bool(self.devices) and self.devices[0].board_type.name == 'chipdown'
        for task in dl_tasks:
            cores = task.aipu_cores
            last = core_index + cores
            clock = mvm = None
            if not keep_board_settings:
                clock = nn.model_infos.clock_profile(task.model_info.name, self.board)
                mvm = nn.model_infos.mvm_limitation(task.model_info.name, self.board)
            configures.update(_get_configures(core_index, last, clock, mvm))
            core_index = last

        if configures:
            conf = ', '.join(f"{k}={_human_readable(k, v)}" for k, v in configures.items())
            LOG.debug("Reconfiguring devices with %s", conf)
            ready = [self.context.configure_device(d, **configures) for d in self.devices]
            if not all(ready):
                with utils.spinner():
                    while not all(self.context.device_ready(d) for d in self.devices):
                        time.sleep(0.3)
            # _get_configures passes device_firmware, so this may have reloaded the
            # firmware and reset the log level set at open.
            self._set_device_log_level()
        return _get_core_clocks(self.context, self.devices[0], 0, last)

    def configure_boards_and_tracers(self, nn, tracers):
        core_clocks = self._configure_boards(nn)
        new_tracers = []
        devices = [d.name for d in self.devices]
        for tracer in tracers:
            try:
                tracer.initialize_models(nn.model_infos, self.board, core_clocks, devices)
            except Exception as e:
                LOG.warning(f"{e}, skip trace")
            else:
                new_tracers.append(tracer)
        return new_tracers

    def get_board_type(self) -> config.Board:
        return self.board

    def start_device_log(self, tracers: Tracers) -> None:
        self.stop_device_log()
        if not self.devices:
            return
        # getattr: a tracer need not derive from inf_tracers.Tracer
        readers = [r for t in tracers if (r := getattr(t, 'device_log_reader', None)) is not None]
        for device in self.devices:
            with _readers_lock:
                free = [r for r in readers if (id(r), device.name) not in _readers_in_use]
                keys = [(id(r), device.name) for r in free]
                _readers_in_use.update(keys)
            if free:
                log = DeviceLog(self.context, [device], free)
                self._device_logs.append((log, keys))
                log.start()
        if self._device_logs:
            # A pipeline that ends on its own (a file source, --frames) never reaches
            # stop_pipe. atexit runs before the interpreter finalizes; a line the logger thread
            # delivers during finalization can abort the process.
            atexit.register(self.stop_device_log)

    def stop_device_log(self) -> None:
        atexit.unregister(self.stop_device_log)
        logs, self._device_logs = self._device_logs, []
        for log, keys in logs:
            log.stop()
            with _readers_lock:
                _readers_in_use.difference_update(keys)

    def release(self) -> None:
        self.stop_device_log()
        self.context.release()


def create_device_manager(
    pipe_type: str,
    override_board: config.Board = config.Board.none,
    deploy_mode: config.DeployMode = config.DeployMode.QUANTCOMPILE,
    device_selector: str = '',
) -> DeviceManager:
    '''Create a device manager for the given pipe type.

    Use it as a context manager or ensure you release the device using :meth:`release` when you are
    done with it.

    `override_board` can be used to force the board type to a specific value.  This is used to
    override the detected type and only impacts limitations normally applied to core on M.2 to
    control power restrictions.

    `device_selector` can be used to select a specific device by name or index.  If empty, all
    available devices will be used.  Alternatively it can be a commma seperated list of device
    indexes or device names as returned by axdevice.
    '''
    if pipe_type not in ['torch', 'quantized'] and deploy_mode not in (
        config.DeployMode.QUANTIZE,
        config.DeployMode.QUANTIZE_DEBUG,
    ):
        try:
            return _AipuDeviceManager(override_board, device_selector)
        except ImportError as e:
            if e.name != 'axelera.runtime':
                # The runtime is there but could not import - a dependency of
                # its own is missing, or a C extension failed to load. That is
                # a broken install, not a compile-only one, and hiding it here
                # would turn it into a silent device-less compile.
                raise
            # No runtime installed, which is a compile-only install rather than
            # a broken one. Deployment does not need a device, so fall through
            # to the null manager the same way a missing device does.
            LOG.info(f"No runtime available, continuing without a device: {e}")
        except OSError as e:
            info_or_error = LOG.info if sys.platform == 'darwin' else LOG.error
            info_or_error(f"Failed to create device manager: {e}")

    return _NullDeviceManager()


def detect_board_type() -> config.Board:
    '''Quickly detect board type without creating a device manager.

    On failure returns config.Board.none so this can be used as a light touch
    detection.
    '''
    try:
        dm = create_device_manager('gst')
    except (OSError, RuntimeError) as e:
        LOG.debug(f"Failed to create device manager: {e}")
        return config.Board.none
    with dm:
        return dm.get_board_type()


def _board_type_as_board(board_type: runtime.BoardType, name: str) -> config.Board:
    if board_type.name == 'm2':
        return config.Board.m2
    if board_type.name.startswith('alpha'):
        raise RuntimeError(f"Failed to detect {name}")
    if board_type.name in ('europa_pcie', 'europa_devboard'):
        return config.Board.europa
    if board_type.name in ('pcie', 'sbc'):
        return config.Board.pcie  # Metis PCIe / SBC boards
    if board_type.name == 'chipdown':
        # A customer board around the Metis chip. Its power and thermal envelope
        # is the customer's, so no form-factor tuning (the M.2 MVM cap) applies;
        # the board's own clock/MVM settings stay as configured.
        LOG.debug(f"Chip-down board {name}: no form-factor specific settings apply")
        return config.Board.pcie
    LOG.warning(f"Unknown board type {board_type.name} from device {name}, assuming pcie")
    return config.Board.pcie


def _host_can_set_mvm_limit(device: runtime.DeviceInfo) -> bool:
    '''Whether the host can request a per-core MVM limit, as the board reports it.

    Requesting is not owning: where the firmware also limits MVM utilisation
    (the 113m's power control loop), the lower of the two limits applies.

    Decided on the board's capabilities, not its type or generation, so a
    board without a firmware power control loop keeps the host-side settings
    whatever product it is. A runtime that cannot report capabilities is a
    broken install and fails here rather than silently picking a policy.
    '''
    from axelera import runtime

    return bool(device.board_capabilities & runtime.BoardCapability.host_mvm_limit)


def _is_europa_device(device: runtime.DeviceInfo) -> bool:
    hw_generation = getattr(device, 'hw_generation', None)
    if hw_generation is not None and getattr(hw_generation, 'name', '') == 'europa':
        return True
    return getattr(getattr(device, 'board_type', None), 'name', '').startswith('europa')


def _get_core_clocks(
    ctx: runtime.Context, d: runtime.DeviceInfo, first: int, last: int
) -> dict[int, int]:
    '''Get the current clock frequencies of the cores AIPU device in MHz'''
    cfg = ctx.read_device_configuration(d)
    clocks = {n: cfg.get(f'clock_profile_core_{n}', None) for n in range(first, last)}
    default_clock = (
        config.DEFAULT_CORE_CLOCK_EUROPA if _is_europa_device(d) else config.DEFAULT_CORE_CLOCK
    )
    default = {n: default_clock for n in range(first, last)}
    if any(v is None for v in clocks.values()):
        if global_clock := cfg.get('clock_profile', None):
            try:
                clock = int(global_clock)
            except ValueError:
                LOG.warning(
                    "Unparseable global clock_profile %r, assuming %s", global_clock, default
                )
                return default
            return {n: clock for n in range(first, last)}
        LOG.warning("No clock profile found in device configuration")
        return default
    try:
        return {n: int(v) for n, v in clocks.items()}
    except ValueError as e:
        LOG.warning(
            "Unparseable frequency from read_device_configuration: %s, assuming %s",
            e,
            default,
        )
        return default


def _get_configures(
    first_core: int, last_core: int, core_clock: int | None, mvm_limitation: int | None
) -> dict[str, Any]:
    '''Configure the AIPU board based on the given configuration and env overrides.'''
    val = config.env.configure_board
    if val == '0':
        LOG.debug("Skipping board configuration")
        return {}

    if val != '1':
        parts = val.split(',', 2)
        try:
            if clock := parts[0]:
                core_clock = int(clock)
            if mvm := len(parts) > 1 and parts[1]:
                mvm_limitation = int(mvm)
        except ValueError as e:
            msg = str(e).capitalize()  # for consistency, 'invalid literal...'
            raise ValueError(f"Badly formatted AXELERA_CONFIGURE_BOARD : {msg}") from None

    configures = {}
    if first_core == 0:
        configures['device_firmware'] = '1'
    for core in range(first_core, last_core):
        if mvm_limitation is not None:
            configures[f'mvm_utilisation_core_{core}'] = mvm_limitation
        if core_clock is not None:
            configures[f'clock_profile_core_{core}'] = core_clock
    return configures
