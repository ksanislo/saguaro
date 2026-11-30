"""engines/q1/tax/rt_levels.py - one ladder for the reasoning-tier ("RT") levels: the level names, their order, and
the two conversions between a level's name and its number.  Every engine spells the levels slightly differently
(the QFN template knows low / medium / xhigh and takes high and max for its xhigh sentence), so a rule that wants
to compare levels - "xhigh and up think with a roomy budget" - compares the ladder's numbers, not the words.

    from q1.tax.rt_levels import RT_LEVELS, resolve_rt_level, rt_level_name

    resolve_rt_level("xhigh") -> 3        rt_level_name(3) -> "xhigh"

A client's own spellings (none, minimal, maximum, a numeric effort) are mapped by the engine's effort table
(serve/frontend.py's EFFORT) before this ladder sees them; resolve_rt_level answers None for anything off the
ladder, so an unknown word never silently reads as a level."""
from __future__ import annotations

# the ladder, lowest first: the position in this tuple is the level.  A level of None (no thinking at all) is not
# on the ladder: it is below all of it, and resolve_rt_level answers None for it.
RT_LEVELS = ("low", "medium", "high", "xhigh", "max")

# the thinking floor of the xhigh level and up, in tokens: a request that budgets its thinking at all gets at
# least this much room when it asks for xhigh or max (an unbudgeted request has no limit and needs nothing).
XHIGH_THINK_TOKENS = 8192


def xhigh_rt_level() -> int:
    """The ladder's number for xhigh: the level a rule like "xhigh and up" compares against."""
    return RT_LEVELS.index("xhigh")


def resolve_rt_level(value) -> int | None:
    """A level as it arrives - a name in any case, or a whole number inside the ladder - -> the ladder's number,
    or None when it is not a level: None or a bool, a word off the ladder, a number outside it (a numeric effort
    of its own table is not a ladder position)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if 0 <= value < len(RT_LEVELS) else None
    key = str(value).strip().lower()
    return RT_LEVELS.index(key) if key in RT_LEVELS else None


def rt_level_name(level) -> str | None:
    """The ladder's name for a level number, or None when it is not one of the ladder's."""
    if isinstance(level, bool) or not isinstance(level, int):
        return None
    return RT_LEVELS[level] if 0 <= level < len(RT_LEVELS) else None
