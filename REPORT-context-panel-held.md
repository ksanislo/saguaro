# context-panel-held — REPORT

The Monitor's Context panel now shows every conversation the box holds in VRAM or RAM,
whatever its state (Ken 12-11). Base `saguaro/q1-rel-136` (v1.3.6, `5e3df4a14f`), branch
`saguaro/q1-context-panel-held`. No GPU was touched; the engine change is syntax-verified
only and the live page / engine build are the manager's.

## What changed, by plan step

**Step 1 — idle-in-slot counts as held (`256920ef57`).**
A conversation whose turn ended but whose slot the engine has not given back yet (BIDLE
releases it) is now counted in the Context panel's **Used**, split VRAM / RAM like an active
row, with its conversation row's Cache column filled. The engine is the authority:
`StrataEngine.holds_conversation(conv_id)` (`serve/qfn_engine.py:3003`) reads the per-slot
conversation booked when the prompt went in (`slot_conv`, `:1198`), the solo/main session's
(`main_conv`, `:1202`), and the slot's `slot_held` (emptied on BIDLE, `:1289`). The server
stamps every row with an explicit `held` figure (`serve/server.py`, `_conv_held` `:6184`,
applied in `_convs_list`), and `_engine_context` (`:6372`) counts a held row. A row built
without the figure (every engine but QFN today, or an engine that raises) keeps the 1.3.6
reading — not held, no cache claim — so nothing regresses. **1.3.6's guard is kept
byte-for-byte** (see disclosure D4).

**Step 2 — released rows: "in RAM (file cache)" (`65021c8c22`).**
THE BAR stays the KV allocation only (Ken: "that section is only sized for the ram allocated
to available KV"). Nothing outside the KV budget goes in the bar. A released conversation
appears in the panel's conversation **rows** only:
- new `serve/file_cache.py` — `resident_bytes()` (mincore via `libc.mmap`/`mincore`/`munmap`,
  Linux only, never raises) and `FolderProbe` (the saved conversations' session-folder
  aggregate, cached a few seconds, `.session`/`.sessionlog` only).
- `serve/server.py` — `_conv_file_cache` (`:6198`, per row) and `_session_file_cache`
  (`:6214`, the folder tier); released rows read `file_cache` or `on_disk`; the Context
  section gains `file_cache: {bytes: N}` (absent when there is nothing to measure). FREE is
  untouched.
- `serve/web/monitor.js` / `monitor.css` — a `file_cache` row state ("in RAM (file cache)",
  warn tone), a fifth legend cell in the **PARKED colour** (`.c-filecache`, `monitor.css:156`)
  showing the folder's size, and the Cache column. The cell is **not a bar segment** and is
  counted off no capacity (the OS can drop it any moment).

**Step 3 — the engine's real RAM park stays as is.** No change (the plan's "stays as is").

**Step 4 — log wording (`ac3dbf55ea`).**
`generate.cpp` `persist_slot` (`:19057`) gained a `skip` out-param; the elastic-idle tick
reports "its N tokens **given back (already saved on disk)**" (`:23296`) where the
evict-skip-saved path ran (64 of 68 releases on 12-11), instead of the wrong "parked in 0 ms".

**Follow-up (`c2776de82e`).** The slot's conversation is booked at **acquisition**
(`serve/qfn_engine.py:2378`), not only at the BGEN send: between `pick_slot` and the send, a
read that gives way (BYIELD) would otherwise leave its part under the slot's *previous*
holder's name, falsely claiming that conversation as held for the whole re-queue. `slot_held`
is deliberately not cleared at acquisition (the engine's own slot-picking reads it, `:2896` /
`:2912` / `:2970`); the admission overwrite (`:2448`) clears it once the engine truly
overwrites. The transient between the two bookings errs conservative.

**CHANGELOG / VERSION (`86ed5f00b7`).** `CHANGELOG.md` gains `### Saguaro 1.3.7 (unreleased)`
with one user-words bullet; `VERSION` moves `1.3.6` → `1.3.7-dev`. The bump is required, not
cosmetic: `serve/test_update.py::test_version_file_is_the_changelog_s_release` pins the top
CHANGELOG heading to VERSION's release (precedent `bad7c2a059`). The release itself (rc, tag)
stays the manager's.

## Files changed

| file | change |
|---|---|
| `serve/qfn_engine.py` | `slot_conv` / `main_conv` / `holds_conversation` / `session_dir`; booking at acquisition + send |
| `serve/server.py` | `_conv_held`, `_conv_file_cache`, `_session_file_cache`; row `held` stamp; `_engine_context` held counting + file-cache tier; `NOT_HELD_NOW` |
| `serve/file_cache.py` | **new** — mincore `resident_bytes` + `FolderProbe` |
| `serve/web/monitor.js` | `file_cache` row state; legend `fcCell`; Cache column |
| `serve/web/monitor.css` | `.c-filecache` (PARKED colour) |
| `engines/qfn/src/program/generate.cpp` | `persist_slot` skip out-param; elastic-idle log wording |
| `serve/test_context_panel.py` | `HeldIdle`, `FileCacheRows`, `FileCacheModule` |
| `CHANGELOG.md`, `VERSION` | 1.3.7 section + `-dev` bump |

## Tests run

Only the module the plan names, one at a time:

```
/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_context_panel   →  Ran 36 tests, OK
```

New cases: idle-in-slot counted and split (`HeldIdle.test_idle_in_slot_counts_and_splits`);
a released idle row is not held; a row without the figure keeps the 1.3.6 reading; the guard
still trims held idle rows; released+cached shown but not in capacity, released+not cached =
on disk (`FileCacheRows`); the mincore primitive and the folder probe (`FileCacheModule`).
`node --check serve/web/monitor.js` OK; a scratch render confirms 4 bar segments + 5 legend
cells with the figure, unchanged without it. `serve/qfn_engine.py` and `generate.cpp` are not
exercised by these tests (they need a live engine / GPU build) — see below.

## GPU — not touched, left to the manager

No CUDA/HIP test binary, engine, or `nvidia-smi` was run. `generate.cpp` was verified by a
syntax-only compile (`nvcc -std=c++20 … -c`, rc 0, no warnings; object deleted). **Building the
engine, the live page check, `serve/test_dashboard.py` and `serve/test_conv_titles_ui.py`
(page tests), and the full serve / qfn suites are the manager's** — the plan says "No GPU
(manager checks the live page after deploy)" and the run was told to execute only the test
modules the plan names.

## Disclosures and open questions

- **D1 — mincore reads 0 on ZFS.** A scratch probe proved `resident_bytes` works (tmpfs →
  65536 B resident) but **this box's `/data/llm` is ZFS, which reports 0** — ZFS holds data in
  the ARC, not the kernel page cache, and per-file ARC residency is not queryable from
  userspace. **If mangonel's session dir is on ZFS, the "in RAM (file cache)" tier will read 0**
  and released rows will show "on disk" even when the ARC holds them. The manager should check
  the live box's filesystem for the session folder. (The measure is correct on tmpfs / ext4 /
  xfs; it is a filesystem fact, not a bug.)
- **D2 — QFN names no per-conversation session file.** The server hook
  `conversation_session_file(conv_id)` is unimplemented by QFN (session file names are random;
  `sess_event=` / `BDONE` / `DONE` carry no paths), so **per-row file-cache figures read
  `None` → released rows show "on disk"**. The Context tier uses the session-*folder*
  aggregate instead, which does work. If per-row granularity is wanted, the engine could carry
  the turn-save path in `sess_event=turn_saved`; that is an engine change beyond this plan.
- **D3 — the plan's engine-edit instruction is obsolete.** The plan (and the run brief) say
  "never edit `serve/qfn_engine.py` by hand; edit `engines/qfn/serve/server.py` and run
  `tools/saguaro/extract_qfn_engine.py`". **Neither path exists in this tree**: commit
  `3b064de7d9` ("QFN: serve/qfn_engine.py is the source; delete Strata's dead server") deleted
  the generator and `engines/qfn/serve`. `serve/qfn_engine.py` **is** the source, so it was
  edited directly. Flagging in case the instruction was meant for a different branch.
- **D4 — the guard is 1.3.6's exact code, not "used + parked".** The plan says "keep 1.3.6's
  guard (used + parked never above the engine's kv + kv_ram)". The guard 1.3.6 actually ships
  (`serve/server.py`, `_engine_context`) trims **`used` only** (`if kbt and held and used *
  kbt > held`); `parked` is not added to the left-hand side — the comment above it has always
  said "used + parked" while the code checks `used`. I kept the code **byte-for-byte** (the
  plan says *keep* the guard) and did not "fix" the comment/code mismatch, since changing it
  would alter behaviour beyond the plan. The held-row counting feeds `used` before the same
  trim, so the guard behaves exactly as in 1.3.6.
- **D5 — the engine's other "no RAM to pin" lines are out of scope.** Step 4 reworded the
  *elastic-idle* line. The separate RAM-tier-exhaustion lines (`generate.cpp:7263`, `:7293`,
  `:7304`, "no RAM to pin …") describe a different event and were left as they were.
- **D6 — fifth legend cell wraps.** With the file-cache cell the `.lgrid` (fixed 4 columns,
  `monitor.css:159`) lays out `[VRAM, RAM, Parked, file cache]` on row 1 and **Free wraps to
  row 2**; without it the 1.3.6 four-cell shape is unchanged. The file-cache cell sits beside
  Parked as intended. The manager may want to eyeball the wrap on the live page.
- **D7 — REPORT committed against the plan's "uncommitted" line.** The plan says
  "REPORT-context-panel-held.md uncommitted"; the run brief says write it **and commit it**.
  The brief wins (precedent: int-136f). The file is named in the shared
  `/data/llm/maya/.git/info/exclude:1113`, so it is committed with `git add -f`.

## Commits (newest first)

```
c2776de82e  book the slot's conversation at acquisition (closes the BYIELD window)
86ed5f00b7  CHANGELOG 1.3.7 line + VERSION 1.3.6 -> 1.3.7-dev
ac3dbf55ea  (4/4) elastic-idle log: "given back (already saved on disk)" on the skip path
65021c8c22  (2/4) released row "in RAM (file cache)" + file_cache.py + monitor
256920ef57  (1/4) idle-in-slot counts as held
```

Step 3 made no change (nothing to commit). Every commit names its paths; no attribution lines.