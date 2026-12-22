# FIX-REPORT-foreign-saves-keep

Fixes for REVIEW-RESULT.md (verdict FIX-FIRST). One FIX-FIRST finding (F1) and three of the five
nits (N2, N3, N5) fixed; N1 and N4 not changed, with the reason each. Every fix committed
separately on `saguaro/q1-foreign-saves-keep`; nothing pushed (the manager's job). No BLOCKED.md:
the one FIX-FIRST ground was coder-fixable and is fixed; N1 is a non-blocking nit the review itself
says the manager may place as a one-line follow-up, not a required plan item.

CPU only throughout - no card touched, no GPU test run here (they are listed at the end).

## Findings -> what changed or why not

### F1 - the docs line that says saves are dropped (`docs/design/arch14/ondisk-formats.md:190`) - FIXED

The §7 "What drops a file" table's QFN row still said "every engine bump drops every session, by
design" and "Keep the behaviour; declare it in the handshake ... instead of letting files vanish" -
false now, and contradicting the parallel §3 row (`:99`) and the §3 prose (`:87-91`) that the docs
commit 7129a12e0 already reworded for the same fact.

Changed `:190` the way `:99` was reworded - the identity binding stays, the drop does not:

> QFN sessions bind the **engine version** in the config digest, so an engine bump changes identity
> | An engine bump no longer drops the sessions: foreign-saves-keep (1.4) moves them to
> `foreign/<identity>/` and restores them when the identity returns (docs/USING.md "Saved
> conversations")

Commit `f32b0a944`. One file, one line.

### N1 - no server text for the two new wire events (`serve/qfn_engine.py:846`) - NOT CHANGED (blocked by the harness rule, not by me)

`session_event_text` maps `deleted`/`foreign` but has no line for the new `kept_aside` /
`moved_back` events, so they get no human-readable server line (they still ride the event log).
The fix would have to go through the generator's sources - `engines/qfn/serve/server.py` and
`tools/saguaro/extract_qfn_engine.py` - and **neither exists in this worktree** (verified:
`engines/qfn/serve/` is absent, `tools/saguaro/` has no `extract_qfn_engine.py`). The brief forbids
editing `serve/qfn_engine.py` by hand, and the file's own header says "This file is the source: edit
it directly" - so there is no sanctioned way to add the two lines here. The plan does not require
it; REPORT-foreign-saves-keep.md:105-111 already flags it. Left to the manager as the review says
("may place a one-line follow-up"). Not a BLOCKED.md item: it is a non-blocking nit, not a required
plan step.

### N2 - the age-cap line can print "0 days" (`session_dir.cpp:1698-1699`) - FIXED

`o_.foreign_max_age.count() / 24` is integer hours/24, so a `foreign_max_age` below 24 h said
"0 days". Now the line prints whole days when the cap is a whole number of days, else hours:

```cpp
const auto age_h = o_.foreign_max_age.count();
const std::string age_s = (age_h >= 24 && age_h % 24 == 0) ? std::to_string(age_h / 24) + " days"
                                                           : std::to_string(age_h) + " hours";
```

The default (336 h -> "14 days") is unchanged. Commit `10d98374c`.

### N3 - the size-cap line can print "0 MiB" (`session_dir.cpp:1703-1704`) - FIXED

A cap below 1 MiB printed "0 MiB". Added the missing tiers so the line names the smallest unit that
is not zero:

```cpp
const std::string cap_s = cap >= (1ull << 30) ? std::to_string(cap >> 30) + " GiB"
                                                : cap >= (1ull << 20) ? std::to_string(cap >> 20) + " MiB"
                                                : cap >= (1ull << 10) ? std::to_string(cap >> 10) + " KiB"
                                                : std::to_string(cap) + " bytes";
```

Commit `10d98374c` (same commit as N2/N5 - one cosmetic-log-line change in one function).

### N4 - exists-then-rename is a TOCTOU (`session_dir.cpp:280`, `:339-340`) - NOT CHANGED (deliberate)

The review notes the window is moot in practice: `open()` is single-threaded at start (the writer
thread begins at `:398`, after both the move-back and keep-aside phases) and the session dir has one
owner process. A truly atomic "never overwrite" would need `link()`+`remove()` instead of
`rename()`, but `link()` fails on file systems without hard-link support (some network / removable
volumes) where `rename()` still works - switching would turn a moot race into a real failure mode on
those volumes. The current `fs::exists(dest)` guard already leaves a taken name for a later open
(`:280`) and never overwrites a live file (`:339`). Left as-is; noted for completeness, as the review
says. No commit.

### N5 - the kept-aside summary is a batch summary (`session_dir.cpp:367-373`) - FIXED

A batch mixing a model-change file and a config-change file said "model and config fingerprints
changed" though no single file changed both. Reworded the both-non-zero arm to "model and/or config
fingerprints changed", which is accurate for a mixed batch and for a single file that changed both.
The single-kind arms ("model fingerprint changed" / "config fingerprint changed") are unchanged, so
the tests' exact-string assertions (`session_dir_test.cpp:351`, `:375`) still hold. Commit
`10d98374c`.

## Open question carried from REPORT (not a finding, not changed)

A moved-back save keeps its original mtime, so one kept aside past the live area's 7-day `max_age`
default is removed by the live rule at the next `open()`. This follows the plan literally ("Keep the
existing LRU/age rules for the live area unchanged" / "restore as usual"). It is a design call for
the manager (REPORT-foreign-saves-keep.md:98-104), not a defect against the plan - left untouched.

## Checks re-run after the fixes (CPU only; no card touched)

The code change (N2/N3/N5) is in `engines/qfn/src/core/session_dir.cpp`, so I rebuilt and re-ran the
plan's checks. All under `scratch/`, one at a time:

1. **session_dir_test** (the plan's module): `cmake --build scratch/build-cpu --target
   session_dir_test` rebuilt `session_dir.cpp.o` and relinked (rc 0);
   `TMPDIR=scratch/tmpdir ctest --test-dir scratch/build-cpu -R ^session_dir_test$` -> **1/1 passed,
   6.88 s**; direct run: **224 checks passed**, rc 0, no temp left behind - same count as the review,
   no assertion weakened (the N5 reword keeps the tests' exact strings).
2. **CUDA sm_75 build**: incremental rebuild of the review's fresh dir `scratch/review-cuda`
   (arch 75, nvcc 13.1, the toolchain ggml): `cmake --build scratch/review-cuda --target saguaro-qfn`
   recompiled `session_dir.cpp.o`, relinked `libstrata_engine.a` and `saguaro-qfn` -> **rc 0**,
   `qfn/saguaro-qfn` linked (117,792,024 bytes). **Not run** - no card time (below).
3. **HIP syntax check**: `python3 tools/hip_syntax_check.py --rocm
   /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch
   gfx1201 -j 16` -> **rc 0**, "engines/qfn 264 of 264, ggml 56 of 56, models/ 17 of 17, runtime/ 6
   of 6, scratch 6 of 6, src/ 186 of 186, tests/ 75 of 75, tools/ 2 of 2 HIP compiles clean for
   gfx1201" (612 files) - matches the review's numbers; the changed file compiles clean for gfx1201.
4. **check_non_linux**: `python3 tools/check_non_linux.py --ggml-dir
   /data/llm/toolchains/llama.cpp-3cf03257` -> **rc 0**; stub syntax 15 of 17 compile, the two skips
   (`pool.cpp`, `generate.cpp`) are this box's missing headers (environmental, as the review says);
   backend definitions 642 declared / 564 called / all defined in CUDA, HIP, Metal.

## GPU / card work left to the manager (none run here, per the rules)

- The fixes are pure host code (no CUDA/HIP/Metal source touched; the HIP check compiled the changed
  file clean, the sm_75 build linked it).
- `saguaro-qfn` (sm_75) is **built but not run**: on a card, start QFN with `--session-dir`, change
  the identity (config/model change, or drop/re-add `--mtp`), confirm the saves move to
  `foreign/<identity>/` and back, and that the age/size caps remove the oldest with a line (the
  REPORT's list, unchanged; the N2/N3 lines now name hours / KiB / bytes for sub-day / sub-MiB caps).
- The full **CPU ctest suite** and the **GPU-linked ctest entries**; the **Metal build** and the Mac
  end-to-end (the reported 37-conversation / 61 GB case) - not buildable here.

## Commits

- `f32b0a944` - F1: the invalidation table's QFN row reworded (the drop no longer happens).
- `10d98374c` - N2/N3/N5: the kept-aside cap lines name the right unit; the mixed-batch summary says
  "model and/or config".

No `git add -A`, no attribution lines, no push. Relative paths for every command except the checks'
own toolchain paths the brief names; build dirs and temp under `scratch/`; test modules run one at a
time; no `cd`, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; no questions asked.