# Copyright Axelera AI, 2026
# SPDX-License-Identifier: Apache-2.0
"""Board power of a Metis card, read from the firmware monitor stream without sudo.

The firmware samples the card's INA23x power sensors at 200 Hz and puts one message per sensor
on the monitor stream once a second (`AxeDeviceMonBoardPwr` in libaxmonitor's `axe_msg.proto`):
the average, minimum and maximum watts of that second. `axmonitor --record` reads the same
messages through `axsystemserver`; this reads them straight off `libaxldev`, the library the
runtime already ships, so a measurement needs neither tool nor root.

Only one chip of a card reads the sensors. On a four-chip card (150p) that is the first chip,
and the sensors measure the whole card, so the number covers every chip on it, idle ones
included. A card is what one PCIe slot holds (`card_chips`). `open_board_power` reads nothing
while another process holds a chip of the card, then opens only the card's first chip in PCI
order (the one that reads the sensors on every card measured), and at close turns off the
stream it turned on but never the monitor: see `_first_sender`. A card it cannot identify, or whose first chip sends no power message, gives no
reader, and the caller records no power rather than a zero.

A window is the second before its message arrives. `phase_mean` keeps only the windows wholly
inside a phase, so a phase much shorter than a few seconds has no power of its own.
"""

from __future__ import annotations

import ctypes
import logging
import os
import re
import struct
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

MONITOR_SOURCE = 83
"""`STREAM_SOURCE_MONITOR` in the firmware's `sysctl_mem.h`."""

_BOARD_POWER_FIELD = 13  # AxeDeviceMessage.mon_board_pwr
_SENSOR_ID_FIELD = 1
_POWER_AVG_FIELD = 3
WINDOW_S = 1.0
# A message is read up to one poll after the firmware sends it, so its window may have begun
# this much more than WINDOW_S before the stamp.
_ARRIVAL_SLACK_S = 0.2
MIN_WINDOWS = 3
_SYSFS_CLASS = Path('/sys/class/axelera_aipu')
_PCI_SLOTS = Path('/sys/bus/pci/slots')
_PCI_ADDRESS = re.compile(r'^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]$')
_LISTEN_S = 2.5
"""Seconds to wait for power messages after each step: the firmware sends one a second."""
_LIVE_SPACING_S = 0.5
"""A stream is live when two power messages arrive at least this far apart: a backlog left in
the ring from an earlier reader arrives at once, a live stream once a second."""
_ROOT_COMPLEX = re.compile(r'^pci[0-9a-f]{4}:[0-9a-f]{2}$')
"""A PCI root bus's sysfs directory: the parent of every root port."""
_CHIP_NAME = re.compile(r'^([a-z]+-\d+)[-:]([0-9a-f]+)[-:](\d+)$')


def sysfs_name(device: str) -> str:
    """`metis-0:b0:0` for either spelling of a chip (`metis-0-b0-0` is the /dev node's)."""
    match = _CHIP_NAME.match(device)
    if match is None:
        raise ValueError(f'{device!r} is not a chip name like metis-0:b0:0')
    return '{}:{}:{}'.format(*match.groups())


def _pci_order(chip: str) -> tuple[str, int, int]:
    """Sort key of a chip name by its numeric bus: as text, bus `10` sorts before bus `e`."""
    prefix, bus, function = _CHIP_NAME.match(chip).groups()
    return prefix, int(bus, 16), int(function)


def _varint(data: bytes, at: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[at]
        at += 1
        value |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            return value, at


def _fields(message: bytes):
    """Yield (field number, value) of one protobuf message; nested messages stay bytes.

    Raises ValueError or IndexError on bytes that are not a message; `_sensor_reading` skips them.
    """
    at = 0
    while at < len(message):
        key, at = _varint(message, at)
        wire = key & 7
        if wire == 0:
            value, at = _varint(message, at)
        elif wire == 1:
            value, at = message[at : at + 8], at + 8
        elif wire == 2:
            size, at = _varint(message, at)
            value, at = message[at : at + size], at + size
        elif wire == 5:
            value, at = message[at : at + 4], at + 4
        else:
            raise ValueError(f'protobuf wire type {wire} is not used by the monitor stream')
        yield key >> 3, value


def _sensor_reading(message: bytes) -> tuple[int, float] | None:
    """(sensor id, average watts) of one `AxeDeviceMessage`; None for any other or malformed one.

    The stream is the firmware's, so a message this cannot read is stepped over: power is an
    optional field and must never fail the measurement around it.
    """
    try:
        for field, value in _fields(message):
            if field != _BOARD_POWER_FIELD:
                continue
            if not isinstance(value, bytes):
                return None
            power = dict(_fields(value))
            sensor, average = power.get(_SENSOR_ID_FIELD, 0), power.get(_POWER_AVG_FIELD)
            if not isinstance(sensor, int) or not isinstance(average, bytes) or len(average) != 4:
                return None
            return sensor, struct.unpack('<f', average)[0]
    except (ValueError, IndexError):
        return None
    return None


def _readings(chunks: list[tuple[float, bytes]]):
    """Yield (stamp, sensor, watts) per power message; a message may span two reads.

    `chunks` are (perf_counter at the read, the bytes read), in order; the stream is
    length-delimited `AxeDeviceMessage`s, and a message is stamped with the read that completed
    it.
    """
    pending = b''
    for read_at, data in chunks:
        pending += data
        while pending:
            try:
                size, start = _varint(pending, 0)
            except IndexError:
                break
            if len(pending) < start + size:
                break
            message, pending = pending[start : start + size], pending[start + size :]
            reading = _sensor_reading(message)
            if reading is not None:
                yield read_at, *reading


def power_windows(chunks: list[tuple[float, bytes]]) -> list[tuple[float, float]]:
    """Return (stamp, watts) per one-second window from the stream's raw reads.

    A window sums the average power of every sensor the card reports and is stamped with the
    read that completed it. The message carries no firmware time, so a window holds readings of
    one second only by arrival: a sensor id seen again, or a reading more than half a window
    after the window's first, starts the next window. A window missing a sensor the stream
    reports elsewhere is dropped: it would hold part of the card.
    """
    groups: list[tuple[float, dict[int, float]]] = []
    sensors: dict[int, float] = {}
    stamp = first = 0.0
    for read_at, sensor, watts in _readings(chunks):
        if sensor in sensors or (sensors and read_at - first > WINDOW_S / 2):
            groups.append((stamp, sensors))
            sensors = {}
        if not sensors:
            first = read_at
        sensors[sensor] = watts
        stamp = read_at
    if sensors:
        groups.append((stamp, sensors))
    every = set().union(*(group.keys() for _, group in groups))
    return [(stamp, sum(group.values())) for stamp, group in groups if group.keys() == every]


def phase_mean(windows: list[tuple[float, float]], *spans: tuple[float, float]) -> float | None:
    """Mean watts of the windows wholly inside one of the (start, end) `spans`.

    None with fewer than MIN_WINDOWS such windows in all.
    """
    inside = [
        watts
        for stamp, watts in windows
        if any(
            stamp - WINDOW_S - _ARRIVAL_SLACK_S >= start and stamp <= end for start, end in spans
        )
    ]
    return sum(inside) / len(inside) if len(inside) >= MIN_WINDOWS else None


def _library():
    import axelera

    # `axelera` is a namespace package: the library sits under the runtime's install of it.
    found = [Path(p) / 'lib' / 'libaxldev.so' for p in axelera.__path__]
    lib = ctypes.CDLL(str(next(path for path in found if path.exists())))
    lib.axl_dev_init.restype = ctypes.c_void_p
    lib.axl_dev_init.argtypes = [ctypes.c_char_p]
    lib.axl_dev_deinit.argtypes = [ctypes.c_void_p]
    for name in (
        'axl_dev_enable_monitor',
        'axl_fwtrace_enable',
        'axl_fwtrace_disable',
        'axl_fwtrace_open_session',
    ):
        getattr(lib, name).argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.axl_fwtrace_close_session.argtypes = [ctypes.c_void_p]
    lib.axl_fwtrace_poll.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.axl_fwtrace_read.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.axl_fwtrace_read.restype = ctypes.c_ssize_t
    return lib


def card_chips(device: str, *, sysfs_class: Path = _SYSFS_CLASS, slots: Path = _PCI_SLOTS):
    """Return `device` first, then the other chips on its card.

    A card is what one physical PCIe slot holds: the chips whose PCI path passes through the
    device at a slot's address (`/sys/bus/pci/slots/*/address`). On a 150p that is the card's
    own switch and its four chips; a chip seated straight in a slot is a card of one. A switch
    on the host board is not a card, so sharing one proves nothing. A chip in no slot sysfs
    names (an M.2 card, a host with no hotplug slot driver) is a card of one when its upstream
    port is a root port: nothing sits between it and the root complex. Raises LookupError for
    any other chip in no named slot: then the card cannot be told, and nothing is opened.
    """
    addresses = {
        (slot / 'address').read_text().strip()
        for slot in slots.iterdir()
        if (slot / 'address').exists()
    }

    def slot_of(chip: str) -> Path | None:
        path = (sysfs_class / chip / 'device').resolve()
        for node in (path, *path.parents):
            if _PCI_ADDRESS.match(node.name) and node.name.rsplit('.', 1)[0] in addresses:
                return node
        return None

    name = sysfs_name(device)
    slot = slot_of(name)
    if slot is None and _ROOT_COMPLEX.match(
        (sysfs_class / name / 'device').resolve().parent.parent.name
    ):
        return [name]
    if slot is None:
        raise LookupError(f'{name} sits in no PCIe slot sysfs names, so its card is unknown')
    siblings = sorted(
        (
            entry.name
            for entry in sysfs_class.iterdir()
            if entry.name != name and (entry / 'device').exists() and slot_of(entry.name) == slot
        ),
        key=_pci_order,
    )
    return [name, *siblings]


def chip_holders(chips, proc: Path = Path('/proc')) -> dict[str, list[int]]:
    """Return {chip: pids} of the OTHER processes holding a chip's device node open.

    A workload on a chip holds its /dev node, so this tells whether anything else ran on the
    card. It sees only the processes this user may read; another user's are not checked.
    """
    nodes = {'/dev/' + sysfs_name(chip).replace(':', '-'): sysfs_name(chip) for chip in chips}
    held: dict[str, list[int]] = {}
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            fds = list((entry / 'fd').iterdir())
        except OSError:
            continue
        targets = set()
        for fd in fds:
            try:
                targets.add(os.readlink(fd))
            except OSError:  # the fd closed after the listing
                pass
        for node in targets & nodes.keys():
            held.setdefault(nodes[node], []).append(int(entry.name))
    return held


class _Session:
    """The monitor stream of one chip, read on a background thread into (stamp, bytes).

    The stream `turn_on` switches on is switched off again by `close`. The monitor is never
    switched off: its prior state cannot be read, and another reader (axsystemserver) may rely
    on it. The ring may hold messages from an earlier reader; they arrive in the first reads,
    stamped before any phase.
    """

    _SWITCHES = {
        'stream': (
            lambda lib, h: lib.axl_fwtrace_enable(h, MONITOR_SOURCE),
            lambda lib, h: lib.axl_fwtrace_disable(h, MONITOR_SOURCE),
        ),
        'monitor': (lambda lib, h: lib.axl_dev_enable_monitor(h, 1), None),
    }

    def __init__(self, lib, chip: str):
        self.lib, self.chip = lib, chip
        self.turned_on: list[str] = []
        self._thread = None
        self.handle = lib.axl_dev_init(chip.replace(':', '-').encode())
        if not self.handle:
            raise OSError(f'cannot open {chip}')
        if lib.axl_fwtrace_open_session(self.handle, MONITOR_SOURCE) < 0:
            lib.axl_dev_deinit(self.handle)
            self.handle = None
            raise OSError(f'cannot open the monitor stream of {chip}')
        self.chunks: list[tuple[float, bytes]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self):
        buffer = ctypes.create_string_buffer(64 * 1024)
        while not self._stop.is_set():
            self.lib.axl_fwtrace_poll(self.handle, 100)
            size = self.lib.axl_fwtrace_read(self.handle, buffer, len(buffer))
            if size > 0:
                self.chunks.append((time.perf_counter(), buffer.raw[:size]))

    def turn_on(self, switch: str) -> None:
        on, off = self._SWITCHES[switch]
        if on(self.lib, self.handle) < 0:
            raise OSError(f'cannot turn on the {switch} of {self.chip}')
        if off is not None:
            self.turned_on.append(switch)

    def turn_off_all(self) -> None:
        while self.turned_on:
            self._SWITCHES[self.turned_on.pop()][1](self.lib, self.handle)

    def sends_power(self, wait_s: float) -> bool:
        """Whether power messages arrive live (`_LIVE_SPACING_S`) within `wait_s` from now."""
        since = time.perf_counter()
        deadline = since + wait_s
        while time.perf_counter() < deadline:
            time.sleep(min(0.1, wait_s))
            stamps = [stamp for stamp, *_ in _readings(list(self.chunks)) if stamp >= since]
            if stamps and stamps[-1] - stamps[0] >= _LIVE_SPACING_S:
                return True
        return False

    def close(self):
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            self._thread = None
        if self.handle:
            self.lib.axl_fwtrace_close_session(self.handle)
            self.turn_off_all()
            self.lib.axl_dev_deinit(self.handle)
            self.handle = None


class BoardPower:
    """An open reader of one card's power. `windows()` is every window read so far."""

    def __init__(self, session: _Session, card: list[str]):
        self._session = session
        self.chip = session.chip
        #: Every chip of the card, the measured one first: what the sensors cover.
        self.card = tuple(card)

    def windows(self) -> list[tuple[float, float]]:
        # The first window holds whatever the sensors accumulated before the stream opened.
        return power_windows(list(self._session.chunks))[1:]

    def close(self) -> None:
        self._session.close()


def _first_sender(lib, chip: str, listen_s: float) -> _Session | None:
    """An open session on `chip` once it sends power; else None, with what it turned on off.

    The stream needs both the firmware monitor and the stream source on, and libaxldev reads
    neither back on Linux. So it listens first and touches nothing if power arrives; else it
    turns on the monitor, then the stream source, listening after each. `close` turns the
    stream source off if this turned it on, and leaves the monitor on: whether it was on before
    cannot be read, and turning it off could cut another reader such as axsystemserver.
    """
    session = _Session(lib, chip)
    try:
        if session.sends_power(listen_s):
            return session
        for switch in ('monitor', 'stream'):
            session.turn_on(switch)
            if session.sends_power(listen_s):
                return session
    except BaseException:
        session.close()
        raise
    session.close()
    return None


def open_board_power(device: str, listen_s: float = _LISTEN_S) -> BoardPower | None:
    """Return a reader of the power of `device`'s card, or None.

    Metis only. Reads nothing while another process this user can see holds a chip of the
    card (a workload would be in the number, and a second reader would lose its stream). Every
    failure (no libaxldev, a card it cannot identify, a chip that will not open, a stream it
    cannot read) is logged and gives None: power is an optional field.
    """
    try:
        name = sysfs_name(device)
        if not name.startswith('metis-'):
            logger.info('board power: %s is not a Metis, whose sensors this reads', device)
            return None
        lib = _library()
        chips = card_chips(name)
        held = chip_holders(chips)
    except Exception as exc:  # noqa: BLE001 - no reader is a supported outcome
        logger.info('board power: no reader for %s (%s)', device, exc)
        return None
    if held:
        logger.info('board power: not read, other processes hold %s', held)
        return None
    first = min(chips, key=_pci_order)
    try:
        session = _first_sender(lib, first, listen_s)
    except Exception as exc:  # noqa: BLE001 - no reader is a supported outcome
        logger.info('board power: no reader through %s (%s)', first, exc)
        return None
    if session is None:
        logger.info('board power: %s, the first chip of its card, sent no power message', first)
        return None
    logger.info('board power: %s read through %s', device, first)
    return BoardPower(session, chips)
