"""Dates as text, and counting working days: datetime_data, datetime_as_string, busday_offset and its like."""
import builtins as _b
import datetime as _dt

import party.numpy as np

from . import _wide


def datetime_data(dtype, /):
    """(the unit, how many of them) that a datetime64 or timedelta64 dtype counts in."""
    d = np.dtype(dtype)
    if d.kind not in "mM":
        raise TypeError("cannot get datetime metadata from non-datetime type")
    name, count = d._info.unit
    return "generic" if name is None else name, count


_ORDER = ("Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns", "ps", "fs", "as")


def datetime_as_string(arr, unit=None, timezone="naive", casting="same_kind"):
    """Dates as ISO 8601 writes them, down to a unit."""
    a = np.asarray(arr)
    if a.dtype.kind != "M":
        raise TypeError("input must have type NumPy datetime")
    own = a.dtype._info.unit
    zone = timezone if not isinstance(timezone, str) else None
    if isinstance(timezone, str) and timezone not in ("naive", "UTC", "local"):
        raise ValueError(f'Unsupported timezone input string "{timezone}"')
    if unit is not None and unit != "auto":
        wanted = _wide._given_unit(unit)
        if casting in ("no", "equiv", "safe", "same_kind") and casting != "same_kind" and _ORDER.index(wanted[0]) < _ORDER.index(own[0]):
            raise TypeError(f"Cannot create a datetime string as units '{wanted[0]}' from a NumPy datetime with units '{own[0]}' according to the rule {casting!r}")
        if casting == "same_kind" and (_ORDER.index(wanted[0]) > 3) != (_ORDER.index(own[0]) > 3) and _ORDER.index(wanted[0]) <= 3:
            raise TypeError(f"Cannot create a datetime string as units '{wanted[0]}' from a NumPy datetime with units '{own[0]}' according to the rule 'same_kind'")
        unit = wanted[0]
    finest, out = own[0] if unit in (None, "auto") else unit, []
    for value in np._numbers(_wide._numbers_of(a)):
        if value == _wide.NAT:
            out.append("NaT")
            continue
        shown = _shortest(value, own) if unit == "auto" else unit or own[0]
        if timezone == "naive":
            out.append(_wide._date_text(value, own, shown))
            continue
        if timezone == "UTC":
            out.append(_wide._date_text(value, own, shown) + ("Z" if _ORDER.index(shown) > 3 else ""))
            continue
        out.append(_in_zone(value, own, shown, zone))
    room = {"Y": 22, "M": 25, "W": 28, "D": 28, "h": 32, "m": 35, "s": 38, "ms": 42, "us": 45, "ns": 48, "ps": 51, "fs": 54, "as": 57}.get(finest, 1)
    return np.array(out, dtype=f"U{_b.max((room, *map(len, out)))}").reshape(a.shape)[() if not a.shape else Ellipsis]


def _shortest(value, unit):
    """The coarsest unit that says all of a date."""
    days, rest = _wide._moment(value, unit)
    if not rest:
        return "D"
    for name in _ORDER[5:]:
        if rest % _wide._ticks(name) == 0:
            return "m" if name == "m" else name
    return "as"


def _in_zone(value, unit, shown, zone):
    """A date of UTC in another time zone, with how far that is from UTC."""
    days, rest = _wide._moment(value, unit)
    year, month, day = _wide._civil(days)
    seconds = rest // 10 ** 18
    there = _dt.datetime(year, month, day, seconds // 3600, seconds // 60 % 60, seconds % 60, tzinfo=_dt.timezone.utc).astimezone(zone)
    shift = int(there.utcoffset().total_seconds()) // 60
    moved = days * 86400 * 10 ** 18 + rest + shift * 60 * 10 ** 18
    text = _wide._date_text(_wide._to_unit(*divmod(moved, 86400 * 10 ** 18), (shown, 1)), (shown, 1), shown)
    sign = "-" if shift < 0 else "+"
    return text + (f"{sign}{_b.abs(shift) // 60:02d}{_b.abs(shift) % 60:02d}" if _ORDER.index(shown) > 3 else "")


# ---------------------------------------------------------------- working days

_DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def _week(mask):
    """Which days of the week are worked on, as seven truth values."""
    if isinstance(mask, bytes):
        mask = mask.decode("ascii")
    if isinstance(mask, str):
        text = "".join(mask.split())
        if len(text) == 7 and set(text) <= {"0", "1"}:
            week = [c == "1" for c in text]
        else:
            week = [False] * 7
            for i in range(0, len(text), 3):
                if text[i:i + 3] not in _DAYS:
                    raise ValueError(f'Invalid business day weekmask string "{mask}"')
                week[_DAYS.index(text[i:i + 3])] = True
    else:
        week = [bool(x) for x in np.asarray(mask).tolist()] if np.ndim(mask) == 1 else []
        if len(week) != 7:
            raise ValueError("A business day weekmask array must have length 7")
    if not _b.any(week):
        raise ValueError("Cannot construct a numpy.busdaycalendar with a weekmask of all zeros")
    return week


class busdaycalendar:
    """The days that are worked on: which of a week, without some dates."""

    def __init__(self, weekmask="1111100", holidays=None):
        self._week = _week(weekmask)
        days = [] if holidays is None else np._numbers(_wide._numbers_of(np.asarray(holidays, dtype="M8[D]")))
        self._free = sorted({d for d in days if d != _wide.NAT and self._week[(d + 3) % 7]})
        self._set = set(self._free)

    weekmask = property(lambda self: np.array(self._week))
    holidays = property(lambda self: _wide._timed(np.array(self._free, dtype=np.int64), np.dtype("M8[D]")))

    def _open(self, day):
        return self._week[(day + 3) % 7] and day not in self._set


def _calendar(weekmask, holidays, busdaycal):
    if busdaycal is None:
        return busdaycalendar(weekmask, holidays)
    if weekmask != "1111100" or holidays is not None:
        raise ValueError("Cannot supply both the weekmask/holidays and the busdaycal parameters to busday_offset()")
    return busdaycal


def _dates(x):
    """Dates as numbers of days."""
    a = np.asarray(x)
    a = a if a.dtype.kind == "M" else a.astype("M8[D]")
    if not np.can_cast(a.dtype, "M8[D]", "same_kind" if a.dtype._info.unit[0] in ("Y", "M", "W", "D", None) else "safe"):
        raise TypeError(f"Cannot cast array data from {a.dtype!r} to dtype('<M8[D]') according to the rule 'safe'")
    return _wide._numbers_of(a.astype("M8[D]"))


def _given(result, out):
    if out is None:
        return result if np.ndim(result) else result[()]
    out[...] = result
    return out


def is_busday(dates, weekmask="1111100", holidays=None, busdaycal=None, out=None):
    """Whether dates are working days."""
    calendar, days = _calendar(weekmask, holidays, busdaycal), _dates(dates)
    return _given(np.array([d != _wide.NAT and calendar._open(d) for d in np._numbers(days)], dtype=bool).reshape(days.shape), out)


_ROLLS = {"raise", "nat", "forward", "following", "backward", "preceding", "modifiedfollowing", "modifiedpreceding"}


def _rolled(day, roll, calendar):
    """The working day a date that is none counts as."""
    if day == _wide.NAT or calendar._open(day):
        return day
    if roll == "raise":
        raise ValueError("Non-business day date in busday_offset")
    if roll == "nat":
        return _wide.NAT
    step = 1 if roll in ("forward", "following", "modifiedfollowing") else -1
    at = day
    while not calendar._open(at):
        at += step
    if roll.startswith("modified") and _wide._civil(at)[:2] != _wide._civil(day)[:2]:
        at = day
        while not calendar._open(at):
            at -= step
    return at


def busday_offset(dates, offsets, roll="raise", weekmask="1111100", holidays=None, busdaycal=None, out=None):
    """The date so many working days after another."""
    if roll not in _ROLLS:
        raise ValueError(f'Invalid business day roll parameter "{roll}"')
    calendar = _calendar(weekmask, holidays, busdaycal)
    days, steps = _dates(dates), np.asarray(offsets)
    if steps.dtype.kind not in "iub":
        raise TypeError(f"Cannot cast array data from {steps.dtype!r} to dtype('int64') according to the rule 'safe'")
    dims = np.broadcast_shapes(days.shape, steps.shape)
    found = []
    for day, count in zip(np._numbers(np._stretch(days, dims)), np._numbers(np._stretch(steps.astype(np.int64), dims))):
        day = _rolled(day, roll, calendar)
        step = 1 if count > 0 else -1
        while count and day != _wide.NAT:
            day += step
            if calendar._open(day):
                count -= step
        found.append(day)
    return _given(_wide._timed(np.array(found, dtype=np.int64).reshape(dims), np.dtype("M8[D]")), out)


def busday_count(begindates, enddates, weekmask="1111100", holidays=None, busdaycal=None, out=None):
    """How many working days there are from one date up to another."""
    calendar = _calendar(weekmask, holidays, busdaycal)
    first, last = _dates(begindates), _dates(enddates)
    dims = np.broadcast_shapes(first.shape, last.shape)
    found = []
    for a, b in zip(np._numbers(np._stretch(first, dims)), np._numbers(np._stretch(last, dims))):
        if _wide.NAT in (a, b):
            raise ValueError("Cannot compute a business day count with a NaT (not-a-time) date")
        low, high = (a, b) if a <= b else (b + 1, a + 1)
        weeks, rest = divmod(high - low, 7)
        count = weeks * _b.sum(calendar._week) + _b.sum(calendar._week[(low + k + 3) % 7] for k in range(rest)) - _b.sum(low <= d < high for d in calendar._free)
        found.append(count if a <= b else -count)
    return _given(np.array(found, dtype=np.int64).reshape(dims), out)
