"""The suite's clock in Python subprocesses started by the tests (tests/conftest.py puts this
directory first on PYTHONPATH and the time in CPFN_TEST_NOW). Another sitecustomize further on
sys.path, if any, runs first; then datetime.datetime's now, utcnow and today read a clock that
starts at CPFN_TEST_NOW and ticks. Outside the tests (no CPFN_TEST_NOW) it changes nothing."""

import importlib.util
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
for _p in sys.path:
    _f = os.path.join(_p or ".", "sitecustomize.py")
    if os.path.abspath(_p or ".") != _here and os.path.isfile(_f):
        _spec = importlib.util.spec_from_file_location("_sitecustomize_next", _f)
        _spec.loader.exec_module(importlib.util.module_from_spec(_spec))
        break

_at = os.environ.get("CPFN_TEST_NOW")
if _at:
    import datetime as _dt
    import time as _time

    _REAL = _dt.datetime
    _offset = _REAL.fromisoformat(_at).timestamp() - _time.time()

    class _Meta(type):
        def __instancecheck__(cls, obj):
            return isinstance(obj, _REAL)

        def __subclasscheck__(cls, sub):
            return issubclass(sub, _REAL)

    class FakeDatetime(_REAL, metaclass=_Meta):
        _cpfn_fake = True

        @classmethod
        def now(cls, tz=None):
            return cls.fromtimestamp(_time.time() + _offset, tz)

        @classmethod
        def utcnow(cls):
            return cls.fromtimestamp(_time.time() + _offset, _dt.UTC).replace(tzinfo=None)

        @classmethod
        def today(cls):
            return cls.fromtimestamp(_time.time() + _offset)

    _dt.datetime = FakeDatetime
