# REVIEW-RESULT-port-qsa-gather

**MERGE-WITH-NITS**

Reviewed `git diff 3e72339715714a0d922de4edbc4948f7278e8e19..HEAD` (2 commits: 55118e9b7b step 1,
e33b7346b3 the report; 3 files, +183/-7) against PLAN-port-qsa-gather.md and
REPORT-port-qsa-gather.md. The diff is test-only: engines/qfn/src/kernels/kv_window_parity.cpp gains
the fp16 arm (+13/-6), engines/qfn/CMakeLists.txt a comment (+1/-1), REPORT-port-qsa-gather.md the
record (+169). No engine code, no runtime change, the engine binary is byte-identical. The report's
ALREADY-HAVE verdict (PR 623's on-card gather has been engines/qfn's --kv-resident design since
engine 0.1.5) survived every check I ran on it; the one deliverable the plan named that was missing -
a CPU/GPU parity test for the gather across every streamed format - is completed by the fp16 arm.

## Findings

No high or medium findings. No correctness bug found in the change: I traced the new arm end to end
and every piece lines up with the kernels and the engine's own call shape (details under "The change"
below). The three findings are nits, all in the report or its plan-compliance, none in the tree.

**N-1 (nit, report metadata).** REPORT-port-qsa-gather.md:49-50 says the audit's line numbers are "at
this branch's HEAD~1, the audit's base" - but the two kv_window_parity.cpp citations (:1-13, :286-305,
row 12) resolve against the BASE commit 3e72339 (HEAD~2 from the report commit), not HEAD~1
(55118e9b7b, which already carries the fp16 arm: there the header runs to :15 and the checks sit at
:295-316). Every other cited file is untouched by the diff, so those references resolve identically at
either commit - I verified them all (list below). The citations are accurate against the audit base;
only the commit label is off by one.

**N-2 (nit, plan deviation, disclosed).** The plan asks for "One CHANGELOG line under 1.3.6 in user
words"; the diff ships none. REPORT §4 discloses this and cites the house precedent - 8233a80184
(port-basalt-glm-kv-int8's ALREADY-HAVE), verified: that commit touches only its REPORT file, no
CHANGELOG line. The change is test-only (nothing user-visible ships; a test binary is not a user
artifact), so the omission is the right call on the merits; recorded for the record. The plan's
"never commit REPORT/PLAN" is likewise deviated-from for the REPORT (committed as e33b7346b3): the
report discloses it (§8.5, operator instruction wins), the house way is to commit the report
(8233a80184 did exactly that, "the house way" in its own body), and the PLAN stayed uncommitted
(verified: untracked, named by the shared info/exclude at :1088 via git check-ignore, never read).

**N-3 (nit, disclosed risk, not a defect).** The fp16 arm has never run anywhere - built here, run by
no one, first run the manager's card test (REPORT §8.2). That is correct under the run rules (no GPU
here) and the risk assessment holds up under my read: the arm's pool layout mirrors kv_stream_parity's
proven fp16 arm (kv_stream_parity.cpp:70 allocates `rows * s.head_dim` uint16_t = the same
head_dim*2 bytes a row as the new kv_window_parity.cpp:88), and its per-cell append mirrors the
engine's own fp16 window path (verify.cpp:2179-2182; there is no batched fp16 steps kernel - grep for
kv_append_*f16*_steps / *half*_steps over engines/qfn is clean, so "the engine has no fp16 steps
kernel" is true). The arm cannot pass vacuously: the row fails on zero misses, on overflow, or on
`misses >= lookups` (kv_window_parity.cpp:321), and n_slots (~700+6*(cap/4)) is far below n_blocks
(10000), so eviction is forced.

## The change (correctness trace)

- **Pool layout** (kv_window_parity.cpp:87-89): `mk(s.head_dim * 2, &p.k_pool/v_pool)` - 2 bytes a
  value, matching the kernel's `[page][kv_head][page_size][head_dim]` fp16 layout (qsa.cu:130-142:
  row = (page*kv_heads + h)*page_size + pos%page_size, head_dim uint16_t a row) and the per-block
  byte count of runs_of's fp16 branch (kv_stream.cu:57-62: rows * head_dim * 2). The `mk` lambda's
  T deduction gives uint16_t (KvHostPools::k_pool's type, kv_stream.hpp:33-34), so the cast is exact.
- **Append shape** (kv_window_parity.cpp:114-118): one `kv_append_step` per cell with
  `steps + t*kStepCount`, `kc/vc + t*cur` (cur = n_head_kv*head_dim) - offsets in range of the
  kMaxWin-sized buffers, and the same shape as the engine's batched-window fp16 path
  (verify.cpp:2180-2182, `step_ + t*kStepCount`, `kcur_ + t*NKV*HD`). The host copy is written by the
  kernel for fp16 (qsa.cu:138-142, `host.k_pool/v_pool` guarded on presence), so check 1 (host copy ==
  resident reference, byte for byte) and check 2 (every resident slot == its block) are real coverage
  of the gather's write side for the fourth format.
- **Format dispatch**: `kv_stream_resolve` receives fmt through to runs_of (kv_stream.cu:268, :35-64 -
  the else branch is fp16); `qsa_decode_attn_batch` reads the pools through the page table unchanged
  (the residency map is the page table, kv_stream.hpp:5-7). The ring arm (kv_ring_restore's runs_of
  else-branch, kv_stream.cu:283-285) is format-generic, so check 4 extends to fp16 as the report says
  (§8.6 flagged it as new coverage, not a risk - agreed).
- **Existing formats unchanged**: the int8 branch is now explicit (kv_window_parity.cpp:85-86,
  :111-113) with calls byte-identical to the old fall-through; the RNG seeds are untouched
  (`rng(11 + 5*fmt + graphs)`, :156), so the q4_0/int8/K8V4 runs reproduce exactly as before. main()'s
  list gains kKvF16 at the front (:334) - 8 rows (4 formats x direct/graph), matching the report's
  §7 expected output.
- **Graph capture**: the fp16 arm's loop is plain kernel launches on the captured stream - capturable
  like the other formats' (record_app/record_att, :204-227).
- **Feature OFF**: vacuous - no feature added, no engine code touched, no new switch (the plan's
  SAGUARO_* naming rule not engaged). The CMakeLists change is a comment inside the existing
  `if(SAGUARO_ENABLE_CUDA OR SAGUARO_ENABLE_HIP)` test block (:1673-1676); the test target and the
  engine binary are unaffected.

## Checklist

- **Correctness bugs**: none found (trace above). The diff is test-only; the engine binary is
  byte-identical (commit 55118e9b7b's claim verified against the diff: no file outside the test target
  changed).
- **Behaviour with the feature OFF**: unchanged - vacuously (no feature, no engine code). The three
  existing test formats run bit-identically (seeds and calls unchanged, above).
- **Locks / threads / stdout**: nothing added. The test is single-threaded; no lock exists in it; the
  only stdout change is the format-name string in the existing per-row printf (kv_window_parity.cpp:318
  unchanged in shape), so no new interleaving surface.
- **Generated files**: serve/qfn_engine.py is NOT in the diff (the whole diff is the 3 files above) -
  the generated-file rule is honoured trivially. The changed file is a hand-written test, not
  generated.
- **Tests really exercise the change**: yes. The fp16 arm drives the engine's own window call shape
  through all five checks (host-copy bytes, resident-slot bytes, bitwise streamed-vs-resident
  attention, ring, no fault), with the counter guards (:321) preventing a vacuous pass. What the arm
  adds that nothing had: fp16 at the WINDOW level with a host copy (kv_stream_parity covers fp16 only
  one-cell-per-call, kv_stream_parity.cpp:92). The arm is new and unrun - N-3.
- **No paths outside the repo, no secrets**: the code diff carries no absolute path and no secret. The
  report body names two external paths (REPORT §2: the plan's /data/llm/saguaro-q1-up-poly-1211/ and
  .../upstream-1211/diffs/) and states both were NOT read - the required transparency; the substitutes
  are in-worktree and verified: scratch/REPORT-up-poly-1211.md recovered from commit 9c432f2039 (the
  commit carries the file, verified) and scratch/strata/pr623.diff (gh-fetched, house precedent):
  8 files, all under engine/src/poly/, +774/-1 (782 "+" lines incl. 8 headers, 9 "-" incl. 8 headers -
  matches), with attn_stream_qsa, lend_map/lend_give (16384-cell steps, diff:231), the 4096-row mc
  cache cleared on rewind (diff:173, :394), dequant_q4_to_q8 (diff:442 etc.), the qsa_gather_cache
  test (diff:697+), the HIP/Metal/SYCL compile-out guards (diff:285 etc.) and the bit-exact-after-
  rewind regression (diff:93-145) - every mechanism row of the report's §3 table checks out against
  the diff. scratch/ is gitignored (.gitignore:22, via check-ignore).
- **Report line references** (all opened, all resolve at the base; N-1's label aside):
  kv_stream.cu:35-64 (runs_of), :91 (resolve_kernel), :105-116 (ascending ids, one lookup per block,
  atomicCAS -1->-2), :118-152 (clock sweep), :172 (copy_kernel), :215/:272 (ring table), :283
  (kv_ring_restore), :266-268 (launches); kv_stream.hpp:5-7/:16-17/:33-34/:86-87/:105-107;
  qsa.hpp:390-395; qsa.cu:122-143 (kv_append_kernel incl. the fp16 host write :138-142), :424/:664
  (kv_gather); kv_q8.cu:78/:121/:205, kv_q4.cu:141/:227 (gathers);
  qsa_decode_attn.cu:1129/:1262 (batch/step); layer.cpp:1553-1556 (SAGUARO_KV_MAIN_OFF), :2675
  (min 20480), :3719 (qsa_kv_resolve), :3729 (qsa_buffers_bytes), :3985 (per-token resolve),
  :3990-3999 (non-fast scratch gather); verify.cpp:2181/:2201 (per-row fp16 appends), :2285/:2303
  (window resolves); prefill.cpp:1181 (take_stage), :3993 (kv_stage_blocks_from_host), :4768
  (staged pool through the identity table); kv_prefix_keep.hpp:34 (SAGUARO_KV_PREFIX_KEEP);
  engines/qfn/cmake/hip_backend.cmake:136-142 (the HIP glob over src/*.cu - kv_stream.cu included);
  generate.cpp:724-725 (the kv/kv_resident options), :1153-1163 (the --kv fp16|int8 / q4_0 / k8v4 /
  --kv-resident help - the four streamed formats the report names are exactly these);
  saguaro.py:11071-11072 (--kv int8 --kv-resident 32768); kv_stream_parity.cpp:1-13/:240-246 (fp16
  arm at :242); kv_window_parity.cpp:1-13/:286-305 at the base (N-1).
- **Plan compliance**: named-path commits (55118e9b7b: the 2 code files only; e33b7346b3: the report
  only); no attribution lines (grep over both commit bodies: clean); new build dir only
  (scratch/build-qsa-gather); no GPU runs; credit for PR 623 in the commit body (55118e9b7b's body:
  "PolyStrata PR 623 ... MIT source (PR 623) credited here") - NOTICE.md not engaged because no source
  was ported, which the report discloses (§4) and the basalt precedent supports; the plan's
  "copy the named reports/diffs into your worktree first" was impossible from outside paths under the
  run rules - the gh-fetched diff and the git-history recovery are disclosed substitutes (REPORT §2)
  and their content verifies (above).
- **Reviewer's own runs** (CPU-only, in-worktree, one at a time): tools/check_pre75.py rc 0 (184 CUDA
  sources - matches the report's claim); tools/check_hip_compat.py rc 0 (the SyntaxWarning is
  pre-existing, rc unaffected); incremental `cmake --build scratch/build-qsa-gather --target
  kv_window_parity` rc 0, up-to-date with HEAD (the committed sources compile and link; the coder's
  build log shows no warning from the changed file - its only appearance is the "Building CXX object"
  line, the warnings are the pre-existing iq_kernels.cu ones); git plumbing and check-ignore for the
  exclude claims (:42 names REVIEW-RESULT.md, :1088 PLAN, :1089 REPORT - queried through git, the
  shared exclude file never read). tools/check_non_linux.py not run: the plan names it "when you touch
  shared core" and the diff touches none. No GPU of any kind: no test binary run, no engine, no
  nvidia-smi; the CUDA toolchain was used to compile only.

## The manager's card tests (GPU - not run here)

1. `ctest -R kv_window_parity --output-on-failure` (engines/qfn build) - the changed test. Expected:
   PASS, EIGHT rows (fp16, q4_0, int8, k8v4 x direct/graph), each with `host/ring-host bad 0, stale
   slots 0`, misses > 0, no overflow. The fp16 rows are new and have never run anywhere - this is
   their first run (N-3).
2. `ctest -R kv_stream_parity --output-on-failure` - unchanged (four formats); re-run only to confirm
   the tree is green beside the new arm.
3. HIP (mortar, gfx1201): the fp16 arm adds no device syntax, so the HIP compile of the target is
   by-construction safe; running kv_window_parity there is optional (report §7.3). No engine
   re-measurement is owed: the engine binary is unchanged (test-only).

## Bottom line

MERGE-WITH-NITS. The change is a correct, test-only completion of the plan's one genuinely missing
deliverable (gather parity across all four streamed formats), the ALREADY-HAVE audit behind it is
accurate against both the PR diff and our tree at every pointer I opened, and the deviations (no
CHANGELOG line, REPORT committed) are disclosed and follow the house precedent. The nits are report-
level bookkeeping (N-1's commit label, N-2's disclosed CHANGELOG omission) and the disclosed
never-run status of the new arm (N-3), whose first run is the manager's card test above.