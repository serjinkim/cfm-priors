"""The suite's clock (tests/conftest.py): every test reads SUITE_NOW, before
H4's and B1's cutoffs, unless it sets another time with the `clock` fixture, in the test process
and in Python subprocesses alike."""

import subprocess
import sys
from datetime import UTC, datetime, timedelta

import conftest
import test_b2_h4_and_family_term as t24

from cpfn.eval import prior_exp

START = datetime.fromisoformat(conftest.SUITE_NOW)


def _close(t, want, slack=timedelta(minutes=5)):
    return want <= t < want + slack


def _subprocess_now():
    code = "from datetime import UTC, datetime; print(datetime.now(UTC).isoformat())"
    r = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    return datetime.fromisoformat(r.stdout.strip())


def test_the_suite_runs_before_both_cutoffs():
    assert START < datetime.fromisoformat(prior_exp.H4_CUTOFF)
    assert START < datetime.fromisoformat(t24.ps.B1_CUTOFF)


def test_the_default_clock_reads_suite_now_everywhere():
    assert _close(datetime.now(UTC), START)
    assert _close(datetime.now().astimezone(), START)
    assert _close(t24.b2s.datetime.now().astimezone(), START)  # b2_summary.py's written_at
    assert _close(t24.ps._now(), START)  # prior_summary.py's analysis time
    assert _close(_subprocess_now(), START)


def test_the_clock_fixture_sets_another_time(clock):
    later = datetime.fromisoformat("2026-12-10T12:00:00-05:00")
    clock.set(later)
    assert _close(datetime.now(UTC), later)
    assert _close(t24.ps._now(), later)
    assert _close(_subprocess_now(), later)


def test_the_clock_is_back_at_suite_now_after_a_test_that_set_it():
    # runs after test_the_clock_fixture_sets_another_time (file order)
    assert _close(datetime.now(UTC), START)


def test_real_datetimes_still_pass_isinstance():
    real = datetime.__mro__[1](2026, 1, 1)
    assert isinstance(real, datetime) and isinstance(datetime.now(), type(real))
