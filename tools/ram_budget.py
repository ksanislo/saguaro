"""tools/ram_budget.py - "How much RAM can Saguaro use?": the setup's one RAM question, shared by every engine.

A machine whose RAM is small next to the model (a laptop beside an IDE and a browser) is asked how much of it the model
may hold; the rest stays with the other apps and the engine reads what does not fit from the SSD. A big-RAM box is not
asked: it runs as a dedicated one, as before. Picking less than the most IS the shared mode (the engine gives memory
back under pressure). Each engine's setup maps the answer to its own knob (Qwen4 on a Mac: the streamed arena; QFN on
CUDA: --resident-budget-gib); this module is only the question's rule and words.
"""
from __future__ import annotations

ASK_RAM_MAX_GIB = 64          # (a machine of this much RAM or less is asked whatever the model)
ASK_TIER_SHARE = 0.5          # (a bigger one is asked when the model's RAM part would take more than this share)
SHARED_SHARE = 0.4            # (the recommendation: about this share of the RAM, at least what the model needs)
STEPS_GIB = (4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)


def asked(ram_gib: float, tier_gib: float) -> bool:
    """Whether the setup asks: RAM of ASK_RAM_MAX_GIB or less, or the model's RAM part (tier_gib: what it would hold
    in RAM run as a dedicated box) more than ASK_TIER_SHARE of the RAM. Never when nothing is in RAM (tier 0)."""
    return tier_gib > 0 and (ram_gib <= ASK_RAM_MAX_GIB or tier_gib > ASK_TIER_SHARE * ram_gib)


def choices(ram_gib: float, floor_gib: float, top_gib: float) -> list:
    """The menu's amounts (GiB, rising): STEPS_GIB between floor_gib (the least the model runs with) and top_gib (the
    most that helps it: all it would hold as a dedicated box), then top_gib itself. Never more than the RAM."""
    top = min(float(top_gib), float(ram_gib))
    floor = min(float(floor_gib), top)
    out = [float(s) for s in STEPS_GIB if floor <= s < top - 1.5]   # (none within 1.5 GB of the top: it stands for them)
    if not out or out[0] - floor > 0.5:
        out.insert(0, floor)
    return out + [top] if top - out[-1] > 0.5 else out


def recommended(ram_gib: float, floor_gib: float, top_gib: float) -> float:
    """The amount Enter takes: the menu's largest at or under SHARED_SHARE of the RAM (its smallest where none is)."""
    cs = choices(ram_gib, floor_gib, top_gib)
    fit = [c for c in cs if c <= SHARED_SHARE * ram_gib + 0.5]
    return fit[-1] if fit else cs[0]


def shown(gib: float) -> str:
    """An amount as the menu says it: '16 GB', '7.5 GB'."""
    return f"{gib:.0f} GB" if abs(gib - round(gib)) < 0.05 else f"{gib:.1f} GB"


def label(gib: float, speed: str, rec: bool, top: bool, least: bool) -> str:
    """A menu line: the amount, what it means for speed (speed: the engine's words, e.g. 'about 40 tokens/s, the rest
    read from the SSD'), and the plain-words note of the first / recommended / last line."""
    note = "fastest, little left for other apps" if top else "leaves the most for your other apps" if least else ""
    if rec:
        note = "recommended" + (f"; {note}" if note else "")
    return f"{shown(gib)} - {speed}" + (f" ({note})" if note else "")
