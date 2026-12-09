"""Pause inference between scheduler steps while the GPU runs hot.

Long prefills hold an Apple Silicon GPU near 95 C for as long as they run. The
guard reads the GPU temperature from the SMC at most every 250 ms when a
scheduler step starts; at or above the limit it holds every engine's next step
until the GPU is a few degrees below it, then lets work go on.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import struct
import threading
import time
from collections.abc import Callable

logger = logging.getLogger(__name__)

RESUME_BELOW_C = 5
_READ_INTERVAL_S = 0.25
_PAUSE_STEP_S = 0.2
_PAUSE_REPORT_S = 30.0
# The SMC writes these in place of a failed sensor read and still reports success.
_PLACEHOLDERS = {struct.unpack("<f", struct.pack("<f", v))[0] for v in (40.0, 1.9)}


class _KeyInfo(ctypes.Structure):
    _fields_ = [
        ("data_size", ctypes.c_uint32),
        ("data_type", ctypes.c_uint32),
        ("data_attributes", ctypes.c_uint8),
    ]


class _KeyData(ctypes.Structure):
    # AppleSMC's SMCKeyData_t: key, version (6 bytes), power limits (16 bytes),
    # key info, result, status, command, data32 and 32 bytes of payload.
    _fields_ = [
        ("key", ctypes.c_uint32),
        ("vers", ctypes.c_uint8 * 6),
        ("p_limit", ctypes.c_uint8 * 16),
        ("key_info", _KeyInfo),
        ("result", ctypes.c_uint8),
        ("status", ctypes.c_uint8),
        ("command", ctypes.c_uint8),
        ("data32", ctypes.c_uint32),
        ("data", ctypes.c_uint8 * 32),
    ]


_READ_BYTES, _READ_INDEX, _READ_KEY_INFO = 5, 8, 9
_FLT = struct.unpack(">I", b"flt ")[0]


class SmcGpuSensor:
    """The GPU temperature the SMC reports, read without root.

    The lowest valid ``Tg*`` reading: system monitors such as iStat Menus show
    it, and under load it runs about 17 C below the hottest sensor.
    """

    def __init__(self) -> None:
        self._connection: int | None = None
        self._keys: list[tuple[int, int]] = []
        self._opened = False

    def _call(self, request: _KeyData) -> _KeyData | None:
        reply = _KeyData()
        size = ctypes.c_size_t(ctypes.sizeof(_KeyData))
        status = self._iokit.IOConnectCallStructMethod(
            self._connection,
            2,
            ctypes.byref(request),
            ctypes.sizeof(_KeyData),
            ctypes.byref(reply),
            ctypes.byref(size),
        )
        return reply if status == 0 and reply.result == 0 else None

    def _open(self) -> None:
        self._opened = True
        path = ctypes.util.find_library("IOKit")
        if path is None:
            logger.info("Thermal guard: no IOKit, so no GPU temperature to watch")
            return
        iokit = ctypes.cdll.LoadLibrary(path)
        libc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("c"))
        iokit.IOServiceMatching.restype = ctypes.c_void_p
        iokit.IOServiceMatching.argtypes = [ctypes.c_char_p]
        iokit.IOServiceGetMatchingService.restype = ctypes.c_uint32
        iokit.IOServiceGetMatchingService.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
        iokit.IOServiceOpen.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        iokit.IOConnectCallStructMethod.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._iokit = iokit
        service = iokit.IOServiceGetMatchingService(
            0, iokit.IOServiceMatching(b"AppleSMC")
        )
        connection = ctypes.c_uint32()
        task = ctypes.c_uint32.in_dll(libc, "mach_task_self_")
        if not service or iokit.IOServiceOpen(
            service, task, 0, ctypes.byref(connection)
        ):
            logger.info("Thermal guard: the SMC is not available, nothing to watch")
            return
        self._connection = connection.value
        count = self._read_count()
        for index in range(count):
            request = _KeyData(command=_READ_INDEX, data32=index)
            reply = self._call(request)
            if reply is None or struct.pack(">I", reply.key)[:2] != b"Tg":
                continue
            info = self._call(_KeyData(key=reply.key, command=_READ_KEY_INFO))
            if (
                info is not None
                and info.key_info.data_type == _FLT
                and info.key_info.data_size == 4
            ):
                self._keys.append((reply.key, info.key_info.data_size))
        logger.info(
            "Thermal guard: watching %d GPU temperature sensors", len(self._keys)
        )

    def _read_count(self) -> int:
        key = struct.unpack(">I", b"#KEY")[0]
        info = self._call(_KeyData(key=key, command=_READ_KEY_INFO))
        if info is None:
            return 0
        request = _KeyData(key=key, command=_READ_BYTES)
        request.key_info.data_size = info.key_info.data_size
        reply = self._call(request)
        return struct.unpack(">I", bytes(reply.data[:4]))[0] if reply else 0

    def read(self) -> float | None:
        """The lowest valid GPU temperature in C, or None when none reads."""
        if not self._opened:
            self._open()
        coolest = None
        for key, size in self._keys:
            request = _KeyData(key=key, command=_READ_BYTES)
            request.key_info.data_size = size
            reply = self._call(request)
            if reply is None:
                continue
            value = struct.unpack("<f", bytes(reply.data[:4]))[0]
            if value in _PLACEHOLDERS or not 0.0 < value < 140.0:
                continue
            coolest = value if coolest is None else min(coolest, value)
        return coolest


class ThermalGuard:
    """Holds scheduler steps while the GPU is at or above ``limit_c``."""

    def __init__(
        self,
        read_temperature: Callable[[], float | None],
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._read = read_temperature
        self._sleep = sleep
        self._clock = clock
        self._lock = threading.Lock()
        self._limit_c = 0
        self._last_read = float("-inf")
        self.pauses = 0
        self.paused_s = 0.0

    def configure(self, limit_c: int) -> None:
        """Set the limit in C; 0 turns the guard off."""
        self._limit_c = limit_c

    def check(self) -> None:
        """Call where a step starts; returns at once unless the GPU is too hot."""
        limit = self._limit_c
        if limit <= 0:
            return
        # Engines of other models wait here while one of them holds the pause.
        with self._lock:
            now = self._clock()
            if now - self._last_read < _READ_INTERVAL_S:
                return
            self._last_read = now
            temperature = self._read()
            if temperature is None or temperature < limit:
                return
            self._pause(temperature, limit)

    def _pause(self, temperature: float, limit: int) -> None:
        self.pauses += 1
        resume = limit - RESUME_BELOW_C
        logger.info(
            "Thermal guard: GPU at %.0f C (limit %d) - pausing until %d C",
            temperature,
            limit,
            resume,
        )
        started = said = self._clock()
        while True:
            self._sleep(_PAUSE_STEP_S)
            reading = self._read()
            if reading is None:
                logger.info(
                    "Thermal guard: the GPU temperature stopped reading - going on"
                )
                break
            temperature = reading
            if temperature <= resume:
                break
            if self._clock() - said >= _PAUSE_REPORT_S:
                said = self._clock()
                logger.info(
                    "Thermal guard: still paused, GPU at %.0f C, %.0f s so far",
                    temperature,
                    said - started,
                )
        paused = self._clock() - started
        self.paused_s += paused
        logger.info(
            "Thermal guard: GPU at %.0f C after %.1f s - going on "
            "(%d pauses, %.0f s in all)",
            temperature,
            paused,
            self.pauses,
            self.paused_s,
        )
        self._last_read = self._clock()


GUARD = ThermalGuard(SmcGpuSensor().read)
