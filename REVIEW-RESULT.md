# REVIEW-RESULT - Q36-P01 text lane (`c13dfb561..3b32925f7`)

**Verdict: MERGE-WITH-NITS.** The range is 8 files / +569 -2, additive, gated, and every load-bearing
claim I could check on CPU held. Nothing is a regression (no in-tree code sends the refused verbs; the
refused lines previously took the same single-ERR path); findings 1-2 are defects in new refusal text
and doc overclaim, worth a quick follow-up, not a blocker. No GPU was used anywhere: builds/tests here
were CPU-only; all CUDA/HIP runs stay with the manager (list confirmed at the end).

Commits: `b48e250e3` (P0 tools), `ecba73c25` (P1 refusals), `ee6eb6130` (CHANGELOG), `3b32925f7`
(REPORT). Trailers clean over the whole range (no Co-Authored-By / Claude-Session / Assisted-by).

## Findings

### 1. MEDIUM - a refused SAVE/RESTORE still kills the engine; bare `ERR` is not the clean refusal here

`engines/qfn/src/qwen35/q36_engine.cu:3712-3718` answers `SAVE`/`RESTORE` with `ERR SAVE: ...`, and
DIVERGENCE entry 17 (`docs/DIVERGENCE.md:598`) says "each answered with an `ERR <verb>: ...` line so
the request fails fast". But of the refused verbs, SAVE/RESTORE is the only one a server actually
sends: `engines/qfn/serve/server.py:3253` (`session_file`, disk sessions, called from
`server.py:5047-5050`), and that exchange treats any line that is not `SAVED`/`RESTORED`/`SERR`/
`SESSION`/`SWAIT`/`FATAL`/`INFO`/`WARN` as out-of-step: `server.py:3335` raises `out_of_step`
(`server.py:3261-3269`) -> EngineDied, engine killed, next request reloads it - a full engine reload
for a 35B, not "fails fast". The other engine's clean refusal is `SERR <invalid|storage|memory|io>
<0|1> <reason>` (`src/program/generate.cpp:20587`), which the server maps to an HTTP status and keeps
the engine in step (`server.py:495-509,3317-3321`). Pre-change the engine said `ERR expected: GEN...`
and died the same way, so this is NOT a regression - but the entry's stated goal is not met for the
one verb family that can actually arrive. Suggest: answer SAVE/RESTORE with `SERR invalid 0 this
engine does not run it yet ...` (in-step refusal, 400 at the API) and leave PAUSE/ELASTIC as `ERR`.

### 2. LOW - `RESUME` is refused with the verb `PAUSE`

`q36_engine.cu:3706-3711`: the branch matches `PAUSE`, `PAUSE ...`, `RESUME` and `RESUME ...` but
always prints `ERR PAUSE: this engine does not pause an answer yet`. A client that sends `RESUME`
gets the wrong verb back - against the roadmap's honest-refusal wording
(`ref/ROADMAP-qwen36-35b.md:147-149`) and against DIVERGENCE:597-598 ("each answered with an
`ERR <verb>: ...` line"), which the SAVE branch does get right via the verb extract at
`q36_engine.cu:3715`. No in-tree sender today (`server.py` never writes PAUSE/RESUME to an engine -
the `RESUME ` it parses at `server.py:2048` is engine *output*), so impact is future harnesses / the
P3 card test. One-line fix: extract the verb the SAVE branch uses.

### 3. LOW - nothing runs the new dispatch

None of the named tests exercises the changed branch: the serve tests passed identically at the base
(the wiring and `test_q36_config` predate the range - `test_q36_config.py` is in the subtree import
`81cdd6a1`), and the C++ branch only runs inside the engine on a card. I pinned the semantics with a
faithful replica of the chain instead (scratch/dispatch_sim.cpp): GEN/BGEN/BSTOP/BYIELD/STOP/QUIT/VRAM
routing unchanged; verbs and prefix-capture as analyzed. The manager's GPU list should therefore
include an explicit refusal round-trip: pipe `SAVE x` / `PAUSE` / `ELASTIC 65536` into a T4
`saguaro-qfn --serve` (q36 model) and expect the three `ERR`/`SERR` lines, before the P2-P4 gates that
"anticipate" them (REPORT lines 161-162).

### 4. LOW - REPORT test table rows 5-6 were vacuous runs

`tools/check_pre75.py` / `tools/check_hip_compat.py` take the **repo root** as their only argument
(`check_pre75.py` main: `root = Path(sys.argv[1])...`; `check_hip_compat.py:main`), so
`tools/check_pre75.py engines/qfn/src/qwen35/q36_engine.cu` (REPORT rows 5-6) treats the .cu file as
a repo root and scans **zero** sources - `check_pre75: 0 CUDA source(s)`, exit 0 unconditionally.
`check_hip_compat.py:101` only walks `src/`, `include/`, `tests/` under the root anyway, so it never
scans `engines/**`. I ran both over the whole repo: exit 0 (pre75: 167 sources; hip_compat clean), and
the new lines are plain stdio with no CUDA/HIP names, so the result is right - but the report's
"checker exit 0" rows say more than what ran.

### 5. LOW - CHANGELOG attributes the q36 serve wiring to the wrong file, and overstates "model-card sampling"

`CHANGELOG.md:26-29` says "the server already runs a `qwen35moe` config (`serve/server.py`: ...
the model-card sampling)". The shipped shared server carries no `qwen35moe`/`qwen3.6` at all (0 grep
hits in `serve/server.py`): it takes the name from the config (`serve/server.py:11431`) and sampling
from the config's `sampling` block (`serve/server.py:10523,10839`). The family wiring
(`FAMILY_MODEL_NAMES`, `model_card_sampling`, `model_arch`) lives in the QFN **standalone** server
(`engines/qfn/serve/server.py:9241-9267,9677`), and only the generic `parallel`->`--batch` /
`vision`->`--vision` / mtp rules reach a shipped config, via `engine_args`/`parallel_args` in the
generated `serve/qfn_engine.py:3533-3600`. The REPORT (line 74) names the right file; the CHANGELOG
should, and "model-card sampling" is not in the shipped path. (REPORT's "engine_args ... the
`qwen35moe` family branch" is also loose - those rules are family-agnostic.)

### 6. LOW - `tools/qwen35/README.md` mis-names the vision gate's dump tool

`README.md:14-17` says `q36_vision_cmp.py` "needs `q36_llama_dump`". What
`q36_vision_cmp.py:103-105` drives is an **mtmd** dump (`--mmproj`, `--image`, `--mm-cpu`,
`text:`/`image:` chunk lines) - history's `q36_mtmd_dump.cpp`, not restored; `q36_llama_dump.cpp`'s
own usage has none of those flags. And `--venc` defaults to `q36_venc.py` next to the script
(`q36_vision_cmp.py:75`), also not restored - the vision gate as committed cannot run without pulling
two more tools + picture fixtures from history (README half-says this; the commit message's
"self-contained" is not true for this tool). The tools themselves are byte-faithful (see verified
below) so only the README can be corrected. Pictures are P5, so no urgency.

### 7. NIT - stray whitespace edit inside item 16, and inconsistent list indents

`ecba73c25` also re-indented two lines of the *previous* entry (`docs/DIVERGENCE.md:588-589`, one
space added) - unintended noise in the entry-17 commit. Rendering is unchanged (both remain
continuation lines of item 16), and the new entry's 1-space `17.` indent follows items 15/16 vs 12-14's
zero-space style, which the file already mixes (see item 13's line 550).

### 8. INFO - prefix capture extends past the intended verbs

`q36_engine.cu:3712-3719` intercepts anything *starting with* SAVE/RESTORE/PARK/UNPARK/ELASTIC
(`SAVEASSET x` -> `ERR SAVEASSET:`; scratch/dispatch_sim). Consistent with the house style already in
the chain (`GEN`/`BGEN`/`BYIELD` prefixes, `q36_engine.cu:3699-3705`) and collision-free against every
input the server writes today (`GEN/BGEN` `server.py:1997,3071`; `BSTOP`; `BYIELD`; `STOP` swallowed by
the reader thread at `q36_engine.cu:3673`; `QUIT` `server.py:3355`; `VRAM` `server.py:1874`; `ENC`
goes to the encoder process, `server.py:3797`). Noted so a future verb cannot silently inherit a
refusal.

## Axes checked clean

- **OFF / byte-identical paths**: the range touches only the q36 path; no Flash-Next source, no
  CMake, no `SAGUARO_HAVE_QWEN35`/gfx906 gate change (`engines/qfn/CMakeLists.txt:892-913` untouched).
  Within the q36 loop the new branches sit before the final `else` only; every existing input line and
  every output line is byte-identical. The whole family stays unoffered (no setup/catalog rows, per
  plan deferral).
- **Rename layer kept (report claim, verified)**: `81cdd6a1:src/qwen35/q36_engine.cu` -> HEAD diff is
  renames only plus exactly the 17 new lines (every removed line contains `strata`; the only added
  non-rename block is the `q36_engine.cu:3706-3722` refusals).
- **Restored tools byte-faithful**: all three blob-hash-identical to `f5ec61040~1:engines/qfn/tools/qwen35/`
  (`q36_lgcmp.py fbf62b535`, `q36_llama_dump.cpp 386cfa51e`, `q36_vision_cmp.py 932291eb6`).
- **Generated file**: `serve/qfn_engine.py` untouched in the range (diff --stat), and re-extracting
  `engines/qfn/serve/server.py` with `tools/saguaro/extract_qfn_engine.py` (into scratch, source
  untouched) reproduces the committed file exactly - generator in sync, no manual edit.
- **Locks / threads / stdout**: the new branches acquire no mutex (the loop's `mu` is already released
  at `q36_engine.cu:3696` when dispatch runs) - no nested/non-reentrant acquire; one `printf`+`fflush`
  line per input line from the run-loop thread only, matching the loop's existing pattern; the detached
  reader thread (`q36_engine.cu:3669-3682`) writes nothing; no new threads.
- **Paths / secrets**: no absolute out-of-tree paths in the diff (only the `<llama>` build placeholder
  in README); no keys/tokens/credentials anywhere new; `tools/qwen35/` is tracked, nothing gitignored
  slipped in.
- **Blocked-bump evidence (report section "P0 engine bump") - holds**: `ref/strata-main/` really ships
  only the qwen35 dir + `docs/QWEN36.md`; the headers the 0.2.24 driver needs are absent from
  `engines/qfn/include/strata/` (6 of 9 spot-checked, incl. `kernels/q36_prompt_route.hpp`, which the
  upstream file includes at its line 28); upstream file is 5658 lines vs our 3983;
  `penalty_history_start`/`penalty_counts_prompt`: 0 references in this tree; and the ref/types
  expert sets are wider than the in-tree source (`ref/types/q36_types.py` `EXPERT_GATE_UP` carries
  10/11/20/147/148/149 that `engines/qfn/src/kernels/cuda/iq_kernels.cu:768-776` `STRATA_GU_FMTS` does
  not) - so the "sets equal to the CUDA source text" test genuinely cannot pass against 0.1.49 and the
  deferral is honest, not avoidance.

## Tests re-run here (CPU-only, one at a time; all match the REPORT table)

`tools/run_qfn_serve_tests.py test_q36_config` OK(4); `... test_family_name` OK(3);
`... test_model_card_sampling` OK(6); `tools.test_rename_upstream` OK(37); `tools.test_check_pre75`
OK(9); `tools.test_hip_compat` OK(5); `tools.check_pre75` whole-repo exit 0 (167 sources);
`tools.check_hip_compat` whole-repo exit 0; `tools.test_readme_models` OK(1);
`g++ -std=c++17 -Iengines/qfn/include engines/qfn/src/qwen35/sampling_test.cpp` -> 269 checks passed.
Not re-verifiable here: the `nvcc` sm_75 compiles the REPORT rows 68-70 (no CUDA toolkit on this box's
PATH); the sm_61/HIP absence the REPORT reports is confirmed.

## GPU / card list for the manager (REPORT lines 148-162 confirmed complete; add one)

sm_61 build (CUDA 12.x box), HIP build (9070 XT), `saguaro-qfn --families` on a T4, `q36_lgcmp.py`
before/after KL gate, `end_marker.py` + `health.sh`, llama.cpp KL/top-1 gate - **plus** the refusal
round-trip of finding 3 and, if disk sessions are ever set on a q36 config, the finding-1 `SAVE`
behavior (currently: engine restart per attempt).
