"""The suite's clock.

Some scripts compare the wall clock with a registered cutoff: scripts/b2_summary.py's deadline
record (written_at against prior_exp.H4_CUTOFF, Dec 1, 2026, 12:00 EST) and
scripts/prior_summary.py's analysis time (against B1_CUTOFF, Dec 2, 2026, 12:00 EST). Their
tests expect a time before both cutoffs, so the tests do not read the real clock: every test
runs on a clock that starts at SUITE_NOW and ticks, unless it sets another time with the `clock`
fixture (clock.set("2026-12-02T12:01:00-05:00")).

The clock covers datetime.datetime.now, utcnow and today in the test process (datetime.datetime
is replaced by a subclass when this file is imported, before any test module loads a script, as
freezegun does; isinstance checks against it still accept real datetimes) and in every Python
subprocess a test starts (tests/_clock/sitecustomize.py on PYTHONPATH reads CPFN_TEST_NOW).
time.time, time.gmtime and file modification times stay the system's: a test that means a file
time sets it with os.utime, as the B2 fixtures do.
"""

import datetime as _dt
import os
import time
from pathlib import Path

import pytest

# Before H4's cutoff (Dec 1, 2026, 12:00 EST) and B1's (Dec 2, 2026, 12:00 EST)
# (tests/test_clock.py checks the order).
SUITE_NOW = "2026-11-30T12:00:00-05:00"

_SHIM = Path(__file__).parent / "_clock"
# the real class, also when a sitecustomize of this suite already replaced it (a subprocess)
_REAL = _dt.datetime.__mro__[1] if getattr(_dt.datetime, "_cpfn_fake", False) else _dt.datetime


class _Clock:
    """A wall clock that reads `start` at the moment it is set and then ticks with the system's."""

    def __init__(self, start):
        self.set(start)

    def set(self, when):
        t = _REAL.fromisoformat(when) if isinstance(when, str) else when
        if t.tzinfo is None:
            raise ValueError(f"the test clock needs a UTC offset: {when!r}")
        self._offset = t.timestamp() - time.time()
        self.start = t
        os.environ["CPFN_TEST_NOW"] = t.isoformat()  # Python subprocesses started from now on

    def timestamp(self):
        return time.time() + self._offset


_CLOCK = _Clock(SUITE_NOW)


class _FakeDatetimeMeta(type):
    def __instancecheck__(cls, obj):
        return isinstance(obj, _REAL)

    def __subclasscheck__(cls, sub):
        return issubclass(sub, _REAL)


class FakeDatetime(_REAL, metaclass=_FakeDatetimeMeta):
    """datetime.datetime with now/utcnow/today read from the suite's clock."""

    _cpfn_fake = True

    @classmethod
    def now(cls, tz=None):
        return cls.fromtimestamp(_CLOCK.timestamp(), tz)

    @classmethod
    def utcnow(cls):
        return cls.fromtimestamp(_CLOCK.timestamp(), _dt.UTC).replace(tzinfo=None)

    @classmethod
    def today(cls):
        return cls.fromtimestamp(_CLOCK.timestamp())


_dt.datetime = FakeDatetime
os.environ["PYTHONPATH"] = os.pathsep.join(
    p for p in (str(_SHIM), os.environ.get("PYTHONPATH")) if p
)


@pytest.fixture(autouse=True)
def _suite_clock():
    """Every test starts at SUITE_NOW (the clock ticks from there), whatever an earlier test or a
    long suite did to it; module-scoped fixtures see the clock as the last test left it."""
    _CLOCK.set(SUITE_NOW)
    yield
    _CLOCK.set(SUITE_NOW)


@pytest.fixture
def clock():
    """The suite's clock, to set another time for one test (clock.set(...)); reset after it."""
    return _CLOCK


def pytest_collection_modifyitems(config, items):
    """Skip tests marked `git` when the package does not run from a git checkout (a zip download)."""
    from cpfn.utils.run_meta import git_state

    if git_state()[0] is not None:
        return
    skip = pytest.mark.skip(reason="needs a git checkout")
    for item in items:
        if "git" in item.keywords:
            item.add_marker(skip)
