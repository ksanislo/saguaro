# R4 - docs/TROUBLESHOOTING.md matches what the engines and server actually print

Plan: PLAN-r4-troubleshooting-audit.md (small, 1.2.5). Base: dev (saguaro/qfn-first), started at b48fcafa2.
Docs only. No GPU touched: nothing here builds or runs GPU code.

## What changed

One file: **docs/TROUBLESHOOTING.md** (+64 lines, committed as f5e4c46b5).

- Step 1 (audit the quotes already on the page): every quoted line still lives in today's code - checked below -
  so **no quote was reworded and no entry was dropped**. That step needed no commit; the check is this report.
- Step 2 (the refusals and warnings a 1.2.5 user would search for): nine new bullets added, each quoting the line
  as the code prints it, its meaning, and what to do. Layout, voice and wrapping follow the page as it was; no
  internal task names on the page (the "as before P124e" tail is cut out of the quoted VRAM-follow lines with an
  elision); SETTINGS.md / SETUP.md / METAL.md / AMD_SAGUARO.md / ROCM-DEVICE-ALLOWLIST.md are linked, not repeated.
- Step 3: links and anchors on the page all resolve (scratch/check_links.py, below).
  tools/test_docs_new_engines.py does NOT list docs/TROUBLESHOOTING.md in its PAGES, so it was not widened; it was
  still run (it covers the other user-facing pages and nothing there moved).

## Step 1 - the quotes already on the page, checked (file:line)

| quoted in the page | where the code says it | verdict |
|---|---|---|
| "nvcc ... cannot build for these GPUs" | saguaro.py:1919 (`nvcc {maj}.{min} ({nvcc}) cannot build for these GPUs; they need {want}`) | alive |
| "unsupported GNU version" | saguaro.py:2425, :2447, :2630; the quoted fix `--setup --host-compiler g++-12` is a real flag (saguaro.py:1946, :2449, :2647) | alive |
| `cuda_profiler_api.h` / `nvtx3/nvToolsExt.h` missing | the includes are real: src/core/glm_fast_path.cu:33 and :36, src/mm3/mm3_main.cpp:51, src/ds4/ds4_main.cpp:43; the SETUP.md link resolves (SETUP.md:321 "If the build fails"; its CPATH/wheel recipe is env-only, no code to match) | alive |
| `./saguaro.sh --report` -> `saguaro-report.txt` | saguaro.py:10285 (--report), :5571, :5656 (ROOT / "saguaro-report.txt"); Windows: START-SAGUARO.bat:35 passes `%*` to saguaro.py | alive |
| `saguaro-<model>.log` | saguaro.py:4244 (`cfg["log"] = str(cfg_path.with_suffix(".log"))`) | alive |
| `--vram-reserve-mib 2048` | saguaro.py:4251 (setup keeps it), SETUP.md:276; anchor SETTINGS.md#the-expert-pools-size -> SETTINGS.md:424 | alive |
| Strix Halo / Gorgon Halo page-file warning | saguaro.py:1553-1556 and :1986 (the size is printed); docs/AMD_SAGUARO.md ("The page file on a Windows APU", :410) | alive |
| "The download stopped: run `./saguaro.sh` again; it continues where it stopped" | saguaro.py:3297 (curl resumes), :3411 ("...run --download-model again: it continues where it stopped") | alive |
| "Port 8080 is in use" / Settings > Port | serve/server.py:11088 (`port N is already in use - is Saguaro (or another server) already running?`); Settings > Port: serve/server.py:4253 set_port, :8881 /api/port, :4288 _save_port (restarts on the saved port) | alive |

## Step 2 - the new entries, line as printed -> where it comes from

1. **`allow` network refusal** - `[saguaro] refused a connection from {ip}: not in "allow" (192.168.40.0/22)`
   serve/server.py:9668-9669; the start-up twin `only clients in: ... (and this PC); others are refused`
   serve/server.py:11371; the bad-entry stop `"allow": "..." is not a network like "192.168.40.0/22" or an
   address` serve/server.py:8031; parsed by parse_allow serve/server.py:8015. (New since 1.2.4:
   CHANGELOG.md:214-219.)
2. **per-key `max_priority` cap** - `[saguaro] key 'agents': priority high asked, low allowed`
   serve/server.py:3762-3763 (_note_priority_cap serve/server.py:3757, one line per key, names the key's own
   "name" or a short hash, never the key); capping logic serve/server.py:3709-3712; key objects
   serve/server.py:7974-8003. (CHANGELOG.md:220-225.)
3. **memory-lock (`ulimit -l`) warning** - at start: "the hard memory-lock limit (`ulimit -l`) is 8192 KiB,
   under the 8 GiB the smallest pinned expert tier needs: ..." saguaro.sh:13-26 (raise_memlock, run at :26);
   at setup: "this PC's memory-lock limit (`ulimit -l`) is 8 GiB, under the 71 GB pinned RAM tier this plan
   sets: the engine pins at most about 8 GiB of it and reads the rest from the SSD, silently (fewer experts
   close, slow answers). ..." saguaro.py:8396-8400 (memlock_tier_warn, called :8614 and :8680); engine side:
   `mlock failed (raise ulimit -l): the limit it hit is 8 GiB, all 71.00 GiB stay pageable` (or "... of ...
   stay pageable") engines/qfn/src/platform/memory.cpp:186-191 and :204-208. (CHANGELOG.md:92-96.)
4. **"VRAM follows use" not engaged** - `saguaro generate: VRAM follows use: OFF on CUDA0 (reason): the
   sessions' context device state is carved whole for --max-context 262144` engines/qfn/src/program/generate.cpp:
   7393-7396, and `... FELL BACK on CUDA0 (--adapt-async is on): ...` :7356-7358; the follow-on `the context's
   device state does not fit in VRAM` :7373; the good case `ENGAGED` :7381. Note: these lines are P124e-era
   (commit 9f61edc6a is an ancestor of v1.2.4) - the page entry documents today's wording regardless; see open
   question 2.
5. **a card too small for the chosen context** - Models page / setup: `the cache is laid out for 32K of the
   256K ceiling - chats run to 32K until it can grow` tools/ik2_fit.py:183-185 (kv_committed, P125e elastic
   start, new since 1.2.4); engine: `NOTE context: the global layers' K / V is laid out for the first 32768
   positions of the 262144 the ceiling allows (SAGUARO_IK2_KV_START) ...` src/ik2/ik2_main.cu:11210-11213 and
   the no-VMM twin :11217-11221; past the grown cache: `the GPU ran out of memory growing the context cache for
   this request (...; a shorter prompt or max_tokens, or a smaller --max-context)` src/ik2/ik2_main.cu:14579-14581;
   MiniMax shortens whole: `context 65536 positions (asked 262144): what this PC's GPU memory and RAM hold`
   src/mm3/mm3_model.cu:2163-2165 (the line exists since before 1.2.4 - v1.2.4 mm3_model.cu:1635 - wording
   unchanged); Qwen3.8's per-request form served to the page: `no VRAM is left for the context of this
   conversation (the engine goes on; the card's expert cache gave all it can first): fewer long conversations at
   once, or a shorter one` engines/qfn/serve/server.py:469-470.
6. **Metal `--batch` warning** - `WARNING: --batch 4 is off: several conversations at once are not in the Mac
   build yet: answering one at a time` engines/qfn/src/program/generate.cpp:6026-6029 with the reason string at
   engines/qfn/include/strata/program/batch_gate.hpp:21; setup twin `--parallel is not in the Mac build yet: the
   engine answers one at a time (not kept in the config)` saguaro.py:5215-5216; the server also says `[strata]
   parallel requests: 4 asked, the engine runs one at a time (its log says why)` engines/qfn/serve/server.py:
   1348-1352 (the page quotes the engine + setup lines only). (CHANGELOG.md:114-117.)
7. **the stale build folder re-configure** - `...: engines/qfn's build options were renamed SAGUARO_*,
   re-configuring it from scratch ...` saguaro.py:2401 (fresh_qfn_build :2396-2401, old-name cache regex
   QFN_OLD_CACHE :2394, called :2484 / :2766 / :2832 / :8146); hand builds: `engines/qfn's build options are
   named SAGUARO_* since 1.2.5; the old STRATA_ names are gone (no aliases): STRATA_USE_HIP: use
   SAGUARO_USE_HIP instead (delete the old entry from this cache and pass -DSAGUARO_USE_HIP=...)`
   engines/qfn/cmake/saguaro_old_names.cmake:22, :28-29. (S11, 0e25e33bf; CHANGELOG.md:125-131.)
8. **ROCm device allow-list refusals** - `no AMD GPU visible (0 devices): Inkling 2 needs one AMD GPU`
   src/ik2/ik2_main.cu:9942-9943; `--gpus 2: 1 GPU visible` src/ik2/ik2_main.cu:9970 (and `--tp N: N GPU(s)
   visible` :9947); `--gpus 3: 2 GPUs visible` src/hy4/hy4_model.cu:2470. (The ik2 visible-count refusals ride
   the post-1.2.4 upstream multi-GPU intake; the doc they pair with, docs/ROCM-DEVICE-ALLOWLIST.md, came in with
   u87 - f6512c89f - and is linked from the entry.)
9. **`not available on sm_XY: ignored`** - `SAGUARO_GDN_CHUNK is not available on sm_61: ignored`
   engines/qfn/src/prefill/kernels.cu:2718 **as of commit 776675dfd, branch saguaro/q1-g14-gdn-chunk-sm61 -
   not an ancestor of HEAD** (merge-base check); on dev's kernels.cu:2704-2716 the force still has no arch
   gate. Kept per the plan's explicit list; see open question 1.

## Tests run (CPU only, one module at a time)

- `tools.test_docs_new_engines` (`/opt/llm/saguaro/.venv/bin/python -m unittest`): **7 tests, OK**.
  It checks README/CHANGELOG/NOTICE/MODELS/SETUP/SPEEDS/HY4-FLASH/INKLING2-MINI only - not this page - so no
  test change was owed; run anyway as the plan's named module.
- scratch/check_links.py (throwaway, checks every markdown link and `#anchor` on the page against the target
  files): **OK**.
- GPU: none owed by a docs diff and none run - no test binaries, no engine, no nvidia-smi. The manager owes
  nothing special; the card runs that already gate 1.2.5 stand as they are.

## Open questions

1. The `SAGUARO_GDN_CHUNK is not available on sm_61: ignored` entry quotes the line as it exists on
   saguaro/q1-g14-gdn-chunk-sm61 (776675dfd), which has NOT merged to dev yet; on dev a forced chunked read on
   sm_61 still dies instead. If G14 lands with different wording, this bullet must follow it; if it does not
   land for 1.2.5, consider dropping the bullet before release (or rewording it to "a switch the card cannot
   run may be ignored and said once" without the exact line).
2. The plan lists "VRAM follows use" among additions since 1.2.4, but the three lines (ENGAGED / FELL BACK /
   OFF) predate v1.2.4 (9f61edc6a is in v1.2.4) and are unchanged since. The entry documents the lines as users
   meet them (elastic paths became defaults across engines in 1.2.5, so more users will see them); flagging the
   date mismatch only.
3. Two lines quoted verbatim carry wording nobody can polish from here: the setup memlock parenthetical reads
   "(fewer experts close, slow answers)" (saguaro.py:8399 - odd but verbatim, the plan is docs-only), and the
   VRAM-follow lines end "as before P124e" (an internal task name), so the entry quotes them with the tail
   elided. If the manager wants the page to carry the full lines, P124e has to come out of the code first.
4. The mm3 `context N positions (asked M)` NOTE and the QFN `no VRAM is left for the context of this
   conversation` 503 wording predate 1.2.4; they are cited inside the one small-card entry as today's
   printed forms, alongside the genuinely new Inkling elastic-start lines.
