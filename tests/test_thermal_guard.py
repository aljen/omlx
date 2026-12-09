from omlx.thermal_guard import RESUME_BELOW_C, ThermalGuard


class _Rig:
    def __init__(self, readings):
        self.readings = list(readings)
        self.reads = 0
        self.now = 0.0
        self.slept = []

    def read(self):
        self.reads += 1
        return self.readings.pop(0)

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds

    def clock(self):
        return self.now

    def guard(self, limit_c):
        guard = ThermalGuard(self.read, sleep=self.sleep, clock=self.clock)
        guard.configure(limit_c)
        return guard


def test_off_never_reads_the_sensor():
    rig = _Rig([99.0])
    rig.guard(0).check()
    assert rig.reads == 0


def test_below_the_limit_reads_at_most_every_quarter_second():
    rig = _Rig([80.0, 81.0])
    guard = rig.guard(88)
    guard.check()
    rig.now += 0.1
    guard.check()
    assert rig.reads == 1
    rig.now += 0.2
    guard.check()
    assert rig.reads == 2
    assert rig.slept == []


def test_at_the_limit_holds_until_the_resume_point():
    rig = _Rig([88.0, 87.0, 84.0, 88 - RESUME_BELOW_C])
    guard = rig.guard(88)
    guard.check()
    assert rig.reads == 4
    assert len(rig.slept) == 3
    assert guard.pauses == 1
    assert guard.paused_s == sum(rig.slept)


def test_a_sensor_that_stops_reading_ends_the_pause():
    rig = _Rig([95.0, 94.0, None])
    guard = rig.guard(88)
    guard.check()
    assert rig.reads == 3
    assert guard.pauses == 1
