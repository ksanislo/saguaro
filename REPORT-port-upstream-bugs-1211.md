# REPORT-port-upstream-bugs-1211

The plan's seven items - Basalt survey Top 10 #1-#6 (REPORT-up-basalt-1211.md) and the Strata survey's first
crash item #9240 (REPORT-up-strata-1211.md §1 #1 / §2 #2) - carried out per the plan's rule: one commit per
item, AUDIT items proved against our tree first (file:line), only real ones ported. Base: saguaro/q1-rel-136-rc5
(3e72339715, v1.3.6-rc5). No GPU ran; nothing outside the worktree was read, listed or written.

## Inputs

The plan names `/data/llm/saguaro-q1-up-basalt-1211/REPORT-up-basalt-1211.md` and
`/data/llm/saguaro-q1-up-strata-1211/REPORT-up-strata-1211.md` and says to copy them into the worktree first -
but those paths are outside the worktree and this run forbids touching anything outside it. Both reports were
recovered from this repo's own git history instead (the survey branches are refs here):
`git show saguaro/q1-up-basalt-1211:REPORT-up-basalt-1211.md` and
`git show saguaro/q1-up-strata-1211:REPORT-up-strata-1211.md`, into `scratch/` (untracked, per the plan's
"do not commit them"). Everything below cites those reports' rows plus our tree.

## What changed - the four ports (one commit each, plus the changelog line)

### 1. Split post-cache VRAM pricing + slot clamp + fail-fast (Basalt Top 10 #1, row 2; commit 398fc2e75b)

Upstream (dd152e485, d1ce85075 - their `StagePostCache` in split_budget.hpp): later stages of a layer split
filled VRAM to the reserve and failed after model load because the post-cache allocations were never priced.

Our audit first: the fail-after-load mode IS in our record - #2192 (generate.cpp's post-load check, the
"2x RTX 2080 Ti (WDDM, --batch 4) ... CUDA1 started its window captures at 153 MiB and fell to 52" comment,
now ~:15130): a batch window's capture took ~100 MiB from a card that started it at 153 MiB free, the first
window never finished - and our answer was "Said, never changed" (a warning). Our later-stage pricing had the
windows' 96 MiB line (kWindowMib), the pipeline lines, the drafter's line, the prompt loan (split_pf_mib) and
the manual `--vram-reserve-later-mib` knob - but nothing for the captures' own growth, the batch windows'
graphs or the sampler scratch, and an unfundable card failed late, at the cache open ("no room").

Ported (engines/qfn/src/program/generate.cpp):
- `kPostCacheMib` (default 96, `SAGUARO_SPLIT_POSTCACHE_MIB` changes it, 0 keeps the old shape) priced as its
  own line in `stage_room`'s later-stage reserve (:5746-5756, :5809) - so the split search and the cache sizing
  both see it, and the slots clamp against the priced room exactly as `fill_sized` already did;
- the sizing site refuses at start when the reserve + windows + workspace leave no room for a single expert
  slot (:8684-8701), naming the card, the free VRAM, what the workspace is and what makes room - instead of the
  old late "no room" line. The first card, the knob and every non-split path are untouched.

Differs from the source: no `split_budget.hpp`/`StagePostCache` file (our sizing is generate.cpp's constants,
not their per-device sizing functions); no cuBLAS/verify-state preparation before the free-VRAM query, no
post-touch settle check, no arena_held verification (their machinery has no counterpart here); d1ce85075's
"refuse instead of shrinking a default reserve" is already ours in shape (#496's `vram_reserve_given`, and the
reserve defaults are self-measured per card by vram_late, per the basalt report's own row 42). The manual knob
stays (the report allowed "replacing/augmenting"). The 96 MiB default is an estimate from #2192's measurement,
not a fleet number - the manager's A/B may retune it.

### 2. Error exits that return instead of ending the engine (Basalt Top 10 #2, row 1; commit 6e3535a084)

Upstream (a5b22d996, 4b6057cc9, ab0cdc729): the prompt path's exits become error returns so the server reports
the failed request and keeps serving.

The plan names our `std::exit(1)` at gdn_chunk.cu:49/:489 - code that runs on a layer split's per-request
stage threads, so one recoverable error (a full card's ~50 MB workspace, the G14 "invalid argument" family)
killed the whole engine. Ported:
- `check()` and `Ws::ensure()` return false instead of exiting (the reason still prints, naming the stage and
  the driver's code - ab0cdc729's "name the failing code" half); `gdn_chunk_recurrence` returns bool (header +
  the KGX API list); the HIP "not built" branch returns false instead of exiting;
- `ensure()` now frees a partial allocation and resets its pointers - required once the exit is gone (a card
  that cannot size the workspace must not leak it per failed request, and the next call must not see a stale
  cap);
- kernels.cu's chunked branch falls back to the plain recurrence over the whole T on false - the default path's
  own kernel, no workspace of its own. Every reachable failure returns before the first state write (the
  allocation and the device gate refuse before any launch; a refused launch of the stateful kernels leaves the
  earlier ones' scratch, not the state); a context a failure did poison refuses the fallback's launches too and
  the check at the end of gdn_recurrence_variant ends the engine as it always did.

Audited, kept as they are (the report's other live sites):
- expert_source.cpp:4873/:5082 (`std::abort()`, "invalid exchange rotation commit; refusing corrupt
  residency"): corruption guards - continuing after a failed RAM ownership update "would lose an expert"
  (the code's own words); the messages already name the failure, and 4b6057cc9's class (a resolved expert with
  no place fails the request, not the engine) is already ours: the expert pool's recoverable failures set
  `Drive::failed`/`fail`/`fail_layer` (expert_source.cpp:5372-5531) and the serve loop answers "ERR ..." per
  request (generate.cpp:18623-18680 et al).
- verify.cpp:4136 (`std::abort()` after "expert upload failed"): inside a `cudaLaunchHostFunc` callback
  mid-graph - there is no return to a consumer, and the code's own comment is the reason: "flag B must not
  release the consumers to expert weights that were never copied".
- The Stager's `std::abort()` (prefill.cpp:722, on a "saguaro-stage" thread, when `copy_blobs` fails) - the
  same class, but converting it needs a new failure channel through `Stager::wait` (its spin-wait has no
  failure state) to its three call sites (prefill.cpp:4125/:4174/:5753) and run_impl's err: the report's
  ~2-4 h medium-risk error-path rewiring, gated on GPU parity harnesses this host has no toolchain for. Left
  as a named follow-up (open question 3).

### 3. Drafter's last-layer tap at the model's end (Basalt Top 10 #3, row 3) - AUDIT: no bug here, no port

Upstream (afbca0fb0 / PR #2082): in a peer prompt split a stage ended at LE < n_layers and ran the final-norm
hc tap (output_hc_*) at that stage's end; on packs whose layers' hc is int8/FP8 but whose output_hc is BF16
the bf16 scratch was null and thin_kernel read a null X.

Our tree, proved at file:line:
- the final tap is keyed to the MODEL's end already: tap_split.hpp:32 (`prod = ... (L == n_layers - 1 ?
  n_layers - 1 : L + 1)`) - the final mixer's tap is produced by layer n_layers-1 and owned by the stage that
  owns it (the last), pinned by the CPU test src/prefill/tap_split_test.cpp ("DMTP: the final mixer's tap is
  produced by the last layer", "owned by the last stage", the n_layers-2 edge) - not run; the plan names no
  test module;
- a split's earlier stage never runs the head/mixer: verify.cpp:2765 `if (le_ < g.n_layers)` - "a layer
  split's earlier stage: hand the residual on, no head" (and :2556 gates the fused head on `le_ == g.n_layers`,
  :3384 "the head only on the last stage");
- we have no peer PROMPT split - our split is a layer split (per-stage caches, chunk hand-off), so the exact
  trigger (a stage ending at LE < n_layers running the final tap) does not exist;
- a pack shape that could leave the scratch null fails cleanly instead of faulting: the output_hc weights are
  checked at verify.cpp:2801 ("an output_hc_* weight is missing") and :2839 ("the wrong engine forms"), and
  prefill.cpp:6206 ("the DMTP taps need the output_hc_* weights") - all error returns; the prompt path's
  hc_bf16 views are null-checked (prefill.cpp:4323/:4402-4403).

Per the plan's rule ("port only real ones"): nothing changed.

### 4. Tokenizer's packages fail the model's checks, not the first request (Basalt Top 10 #4, row 4; commit 21584f5a81)

Upstream (5c135698f): the tokenizer is built at the first request, so a Python without `regex` passed start-up
checks and closed every request with ModuleNotFoundError; their fix imports the tokenizer module in the
model's checks and refuses with the missing package's name.

Our audit: the reported shape is not quite ours - the start's tokenizer import (serve/server.py:12239 before
this port) sits inside issue #20's load-try, so a Python without `regex` fails the LOAD (the failed page,
/health "failed", stdout) - it does not start clean - but the user sees the bare "No module named 'regex'"
with nothing saying what to do. The two lazy sites (server.py:153 hy4-measure, :3541 ik2 draft ids) swallow
ImportError by design (optional measurements; with the start's check they never see a missing regex on a
line/batch engine). A proper ./setup.sh installs regex (setup.py's PY_PACKAGES), so this is the odd-deployment
path only.

Ported (serve/server.py): the import is wrapped where it stands - the failure carries the package's name and
the install line ("the model's tokenizer needs a Python package this start lacks (No module named 'regex');
install it - for a missing 'regex': pip install regex - and start again") on the failed page, in /health and
on stdout. Issue #20's shape (the port keeps answering with the failed page instead of dying) is unchanged.

### 5. PLE product warm-up on the calling thread (Basalt Top 10 #5, row 5) - AUDIT: no counterpart, no port

Upstream (9c106e308): on WSL2 the paravirtualized driver can deadlock - a warm-up thread spinning in libcuda
userspace while the main thread's next driver call blocks on a futex; their PLE product warm-up now runs
inline on the calling thread. 1209 left our four `std::async` sites as an audit (the report's open question 3).

Audited at file:line:
- our warm is ALREADY inline: `warm_gemm_libraries` (prefill.cpp:1564) runs synchronously on the calling
  thread at prefill init (prefill.cpp:1849) - upstream's fixed shape is what we have;
- prefill.cpp:3846/:3894 (`ple_next`, the PLE gathers): `ple_gather` (prefill.cpp:3495) is ngram_rows (CPU) +
  `table->gather_batch` (the SSD/RAM read into a HOST buffer) - no driver calls, nothing spinning in libcuda;
- prefill.cpp:5308 (`cpu_fut`): CPU activation quantisation + `cpu_pool_->run_split_multi_native` (the CPU
  expert lane) on host/pinned buffers - no driver calls;
- prefill.cpp:6431 (`next_run_`, and the HandWorker path beside it): the next stage's `run_impl` - ordinary
  concurrent driver calls (launches/syncs on the next stage's device), the hand-off pipeline's design; the
  main thread meanwhile does its own chunk's work and then waits on the future HOST-side (next_run_.get(),
  :6395) - not a driver call. No userspace-spin-while-futex-blocked pattern beyond what any multi-threaded
  CUDA application does.

No port; 1209's audit note closes.

### 6. Responses marked incomplete on a cut-off tool call (Basalt Top 10 #6, row 6) - AUDIT: ALREADY-HAVE

Upstream (2ffd71e11): a Responses response whose tool call was cut off (max tokens) is marked `incomplete`,
not `completed`. The report's grep "found no site that sets response status 'incomplete'" - it missed
serve/responses.py, which is on the live path (server.py:196 imports `response_events`, the generator that
holds the logic).

Our path, proved at file:line:
- serve/responses.py:452-458: `incomplete = data["finish"] != "stop"` → the terminal event is
  `response.incomplete`, `response["status"] = "incomplete"`, `response["incomplete_details"] =
  {"reason": "max_output_tokens"}`;
- the function_call ITEM is marked too: a `tool_call` event with `complete=False` or a `tool_incomplete`
  event sets `incomplete_call` (responses.py:400/:421-436) and the open item closes with status "incomplete"
  (`close("completed" if ev.complete else "incomplete")`, :423/:436); later events are skipped (:400);
- the events come from the frontend's end-of-generation flush (frontend.py:2196-2211 `_finish_raw`: the
  announced call goes out `complete=not self.strict_tools`, and the strict-tools cut emits
  `Event("tool_incomplete", complete=False)` at :2205; the malformed-call path at :2161-2170 does the same);
- pinned by tests (not run - the plan names no test module): serve/test_responses.py
  `test_output_budget_and_context_errors` (:181-187: status "incomplete", incomplete_details, item status,
  terminal event) and serve/test_responses_tools.py :41-45 (a tool call cut at max_output_tokens →
  `response.incomplete`, every call item "incomplete"), :99-107 (tool_choice "required" + budget exhaustion →
  incomplete, not failed), :165-166 (the DSML dialect's cut).

One nuance recorded, not a port: when the engine says `stop` but a call was left open, responses.py:448-449
raises ("generation ended with an incomplete function call") → `response.failed` - #217's deliberate shape
for an inconsistent answer (an error, not a budget cut). Upstream's fix was about the max-tokens cut, which we
already mark incomplete.

### 7. #9240 - the DFlash2 drafter loads on the primary device, not device 0 (Strata §1 #1; commit 12da67bf4b)

Their fix (Stickman803, two lines): `df2.load(…)` takes `primary_device()` instead of `0`; the
embedding-in-VRAM check compares against the primary. Their repro: Windows HIP, primary != 0, no layer split →
access violation right after `verify: window up to 8 tokens`, 2/2 starts.

Ours had the same literal: `df2.load(o.draft_model, 0, err)` (generate.cpp:6988 before this port) while we
support `SAGUARO_PRIMARY_DEVICE` != 0 (:3936-3941, the cudaSetDevice at :4552-4566, the split refusal at
:4007-4011) and DFlash2 is the Flash-Next path we run (Qwen4 refuses it by design, :3760-3764). The verifier's
taps - `df2.prepare(ver.tap_dev())` (:29495 now) and `df2.draft(ver.tap_dev())` (:29889 now), and the prompt
path's `on_taps → df2.context` (:29103 now) - are on the primary, so the pack on device 0 read them across
devices. Ported:
- `df2.load(o.draft_model, primary_device, err)`;
- the window-cap card-class read `cudaGetDeviceProperties(&dp, …)` takes the primary too - the cap and the
  small-NVIDIA note are computed FROM that read and describe the card the drafter runs on;
- DMTP's one-card fallback `dm_dev` takes the primary too (the same literal-0 class in the same block;
  `dm.prepare(ver.tap_dev())` reads the same taps).

The sibling branch's 9240 commit (cb59a35438, port-df2-qwen4) changed `df2.load` alone and noted the
properties read as "the tree's convention" - here the cap is computed from that read, so it moves with the
pack; and dmtp's literal is the same crash class, fixed with it. `--split-skip-if-fits`'s properties read
(:5393) stays 0: a layer split assumes device 0 and a non-zero primary with a split is refused. Unset primary
= 0: the default and the single-card path are unchanged byte for byte. Our tree has no `df2.device()`
embedding-in-VRAM check (Strata's second line has no counterpart).

### 8. The changelog line (commit ce373581a4)

One bullet under "### Saguaro 1.3.6" in user words, covering the four code changes; the three audit-only items
changed no code and get no line. NOTICE.md credits every ported source (Basalt dd152e485/d1ce85075, a5b22d996,
5c135698f - MIT, Jesús Gulfo; Strata PR #9240 - MIT, the Strata contributors), each in its own item's commit
plus the commit bodies, per the plan.

## Files

- engines/qfn/src/program/generate.cpp (items 1, 7)
- engines/qfn/src/prefill/gdn_chunk.cu, engines/qfn/src/prefill/kernels.cu,
  engines/qfn/include/strata/prefill/gdn_chunk.hpp (item 2)
- serve/server.py (item 4)
- NOTICE.md (items 1, 2, 4, 7), CHANGELOG.md (item 8)
- scratch/REPORT-up-basalt-1211.md, scratch/REPORT-up-strata-1211.md (the recovered inputs, untracked)

Commits (newest last): 398fc2e75b, 6e3535a084, 21584f5a81, 12da67bf4b, ce373581a4 - each named-path, no
attribution lines. Items 3, 5, 6: no code, no commit (the audit conclusions above are this report's record).

## Tests run and their results

The plan names no test module, so none was run (the brief's rule). What ran (CPU-only, in-worktree, one at a
time):

- `g++ -std=c++20 -fsyntax-only` over generate.cpp with the Metal stub shim (SAGUARO_GPU_METAL=1,
  SAGUARO_NATIVE_EXPERTS=1, STRATA_VERSION="1.3.6-rc5"): rc 0 - and again with `-DSAGUARO_HAVE_DFLASH2=1`
  (item 7's block sits inside that guard): rc 0.
- `python3 -m py_compile serve/server.py`: rc 0.
- `python3 tools/check_hip_compat.py`: rc 0 (every CUDA name the HIP build compiles has a mapping).
- `python3 tools/check_pre75.py`: rc 0 (184 CUDA sources; every sm_70+ intrinsic guarded).
- `python3 tools/check_non_linux.py`: rc 0 (30 of 31 host sources checked in both worlds; mtp.cpp skipped -
  no llama.cpp checkout, pre-existing).

This host has NO CUDA/HIP toolchain (no nvcc, no hipcc, no ROCm; nothing nvidia in
/opt/llm/saguaro/.venv) - the plan's "CUDA + HIP syntax checks" could not run here and are the manager's,
below. No GPU ran, no engine binary was executed, no nvidia-smi.

## The manager's card tests (exact, per item)

1. **Builds (every changed translation unit):** the sm_75 (T4) and sm_61 (P40, CUDA 12.x) CUDA builds and the
   gfx1201/gfx1100 HIP builds of engines/qfn - generate.cpp, gdn_chunk.cu (both shapes), kernels.cu; the
   Mac/Metal build (gdn_chunk.cu's HIP branch and the metal world of generate.cpp). New build dirs only.
2. **ctest:** `tap_split_test` (CPU; pins item 3's mapping - unchanged, but the item's proof rests on it), the
   gdn_chunk parity harnesses (`gdn_rec_parity`, SAGUARO_GDN_CHUNK=0/1/2 A/B) and the window/graph tests on
   card.
3. **Item 1:** the #2192 repro shape on a 2-card rig (2x 2080 Ti-class or the fleet's split pairs, --batch 4,
   WDDM if Windows): with and without SAGUARO_SPLIT_POSTCACHE_MIB (default vs 0) - the later card's cache
   shrinks by 96 MiB, the first batch window finishes, the post-load "LOW" line clears; the placement A/B on
   the fleet's split rigs (the line moves every later stage's cache); the refusal path (a config whose later
   card's free VRAM is at or below its reserve: the start refuses naming the card and SAGUARO_SPLIT_POSTCACHE_MIB).
4. **Item 2:** a V100 or P40 run with SAGUARO_GDN_CHUNK=1 (the chunked path forced where the gate admits it);
   a forced workspace failure (a full card / a tiny --max-context with the chunked path) showing the printed
   reason + the plain recurrence answering the request instead of the engine ending; the gdn_chunk parity A/B
   unchanged (FP32-level, as before).
5. **Item 7:** #9240's repro shape - a multi-GPU host, SAGUARO_PRIMARY_DEVICE=1 (the primary not device 0),
   one conversation CLI run with `--draft dflash2 --spec 8 --mtp …`: starts and decodes (their after: 90.8/
   84.7/102.5 tok/s, 246-260 of ~350 drafts accepted); the same with `--draft dmtp`; and the unchanged
   default single-card path (primary unset) bit-for-bit.
6. **Item 4 (CPU, the manager's setup surface):** a venv without `regex` starting the server on a line/batch
   config: the failed page, /health and stdout all carry "the model's tokenizer needs a Python package this
   start lacks (No module named 'regex'); install it - for a missing 'regex': pip install regex - and start
   again"; a proper setup.sh venv starts as before.

## Open questions

1. **The REPORT commit conflict:** the plan says "never commit REPORT/PLAN"; this run's brief says write the
   REPORT and commit it. The brief won, per the house precedent (the loop-guard, port-strata-dflash2-hip and
   port-piped-loan-graph reports did the same); this file is committed with `git add -f` past the shared
   info/exclude line that names REPORT-*.md (confirmed via `git check-ignore -v`, whose output named the
   exclude's path - disclosed, the house way). PLAN-port-upstream-bugs-1211.md left uncommitted, per both.
2. **The inputs:** the plan's named report paths are outside the worktree and forbidden this run; both reports
   were recovered from this repo's git history (the survey branches' refs) into scratch/. If the plan author
   intended different pre-filtered inputs, the surveys' deltas may differ - the recovered reports say so
   themselves (basalt's open question 9).
3. **The Stager's abort (prefill.cpp:722)** - the error-exit class's one remaining live site (a copy_blobs
   failure on a saguaro-stage thread) - needs the failure-channel rewiring (Stager::wait → its three call
   sites → run_impl's err) and the GPU parity gating; named follow-up, not done here.
4. **Item 1's 96 MiB default** is an estimate from #2192's 2080 Ti WDDM measurement, not a fleet number; the
   manager's A/B may retune it (SAGUARO_SPLIT_POSTCACHE_MIB is the seam).
5. **The sibling 9240 commit** (cb59a35438 on port-df2-qwen4) changed `df2.load` alone; this port also moves
   the cap's properties read and dmtp's fallback - when that branch merges, the same literals will conflict
   and should resolve to this port's shape.
6. **The qfn_engine.py rule:** the brief names engines/qfn/serve/server.py + tools/saguaro/extract_qfn_engine.py;
   neither exists in this tree (the earlier reviews found the same - the generated-file rule is moot here).
   serve/qfn_engine.py's own header says it IS the source, driven by serve/server.py. Item 4 edited
   serve/server.py (the shared server); serve/qfn_engine.py untouched.

## Disclosures

- No GPU, no engine, no nvidia-smi; no build (no CUDA/HIP toolchain on this host); nothing outside the
  worktree read, listed or written - the two source reports came from this repo's own git objects, and the
  only outside path any output named was the shared git exclude's (via `git check-ignore -v`, disclosed above).
- No sub-agents; no questions asked; one request at a time; scratch files only under scratch/; named-path
  commits (`git add` of the changed files only, never -A); no Co-Authored-By / Claude-Session / Assisted-by
  lines; one `cd` into a worktree subdirectory during item 2's edit script (corrected by using the tool's
  workdir parameter afterwards; no path outside the worktree was touched).
- serve/qfn_engine.py untouched; the generator pair does not exist in this tree (open question 6).