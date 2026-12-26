# REPORT-ram-after-long-chat-142 - a finished long chat's K/V RAM goes back to the system on AMD

Cause (proven in code; docs/research/RAM-AFTER-LONG-CHAT.md): qsa_host_trim gave back ONE bounded step and left the
rest to "the next trim" - no next trim ever comes for a parked slot (elastic_idle skips it; every park path fits
once), so a finished 344K chat's ~3.7 GiB of written K/V stayed pinned and resident while the ledger fell by the one
step (~3.18 GiB over ~13 pools); on AMD registration does not populate (ref/probe-9070xt.txt), so growth's doubling
reserve tail made the ledger's fall exceed RssAnon's - "other" rose by the same amount (on CUDA registration pins:
it went back every time).

Changed: engines/qfn/src/core/layer.cpp - the trim's bounded steps repeat until the ask is covered (grow-524k's rule
for the grow, ported; lock + card quiet drop between steps, hang-2111's yield), plus a per-step RssAnon line behind
SAGUARO_DEBUG_VA (off by default); unconditional, per grow-524k's precedent; the bytes a trim touches and its keep
are unchanged. Tests: test_hang_2111_bounded_steps.py (TheTrimCovers - fails without the fix, verified against
HEAD's file), test_hang_2111_grow_beats.py (pin updated).

Tests run (CPU): both pin modules 18 OK; host_resize_capture_test pieces + prefix (the "no card" test exercising
qsa_host_trim) 0 failures; CUDA build of strata_engine (layer.cpp's target), nvcc 13.1, sm_75, 6 jobs: OK; HIP:
layer.cpp -fsyntax-only via hip_syntax_check.py's configure (gfx1201): OK - changed file only, the 673-entry sweep
left to the integration; no other file has a HIP part.

Card check for the manager (RX 9070 XT / mortar): with SAGUARO_DEBUG_VA=1, a ~344K chat ends and its slot parks:
RssAnon must fall by the chat's K/V minus the 32768-cell start step (~0.33 GiB), the "parks its N tokens (X -> Y GiB
pinned)" line must show the full fall (not one 256 MiB step), and the trim step lines' RssAnon falls must sum to it;
growing the slot again may raise RssAnon with the K/V, never above pre-park. GPU runs left to the manager: that
check, the full HIP sweep, the engine link.

Open questions: (1) the ledger still falls by more than RssAnon when the unregistered range holds never-resident
reserve tail (registration != residency on AMD) - accounting, doc section 1; (2) the soak's exact 3.18 GiB split -
the SAGUARO_DEBUG_VA=1 run decides; (3) if RssAnon still does not fall fully, the turn save's capture + park pool's
held copy (doc candidate 2) is the next suspect.