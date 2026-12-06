# REPORT-bl48-ik2-confidence-drafting.md

The plan's series is ported: the drafter's probability of each draft (its softmax, from the argmax kernel's own
partials), the drafting window chosen by those probabilities as `SAGUARO_IK2_DRAFT_POLICY=prob` with the learned
take-over, and the opt-in rests (REST / TRUST) and the short prompt through the verify windows (PFX_WIN), with
SETTINGS.md's rows. Four commits on `saguaro/q1-bl48-ik2-confidence-drafting` (base 52b91c6c8, the saguaro/dev tip
the branch was cut at - the plan's 787351163 reference is stale, as bl47's Q8 recorded). No GPU run and no engine
run happened here: mangonel has no ROCm and the cards serve other work; every GPU item is the manager's batch
below, with its exact commands. The default stays `by_pos` and pays nothing for the new rule; the verify path is
untouched (the audit below). No attribution lines; the PLAN file stays uncommitted per the plan's rule, this report
force-added past the shared info/exclude that names REPORT-*.md (the house way, per the run's instructions).

## What changed, per commit

1. **1643e1295 - step 1: the drafter's probability of each draft** (upstream e2981325a's kernel side + 0062fec17's
   array form). `src/ik2/ik2_kernels.cu`: `g_argmax_v` grows to `3 * kArgmaxMaxPartials` with `kLseM` / `kLseS`
   (:5679-5685) - the blocks' largest logit and the sum of `exp(logit - largest)` in the argmax partials' own array,
   no device variable more added, so every other kernel's machine code stays what it was (0062fec17's point);
   `lse_merge` (:5687); `argmax_gemv_i8_part_kernel` takes `want_conf` and tracks the logits' log-sum-exp per thread
   (:5857-5876, the score's arithmetic itself untouched - `lt + noise` is the old expression, the partials an
   extra), the block's partials to the array's rows past the partials (:5913-5924, `MAYA_SHARED` per aeda6bf35);
   `argmax_conf_kernel` merges them and writes the probability of the token taken - a sampled draft's noise taken
   off again (:5930); the host `argmax_gemv_i8` gains `float* conf` (:8626-8644). `src/ik2/ik2_kernels.cuh`
   (:631-635). `src/ik2/ik2_draft.cu`: the Drafter carries `conf` / `conf_h` (pinned) / `want_conf` (:398-400),
   allocated at load with `SAGUARO_IK2_DRAFT_CONF` read there (:845-855); `propose_launches` passes the per-draft
   conf pointer and copies the confs back (:1054, :1062); `propose(..., float* conf_out)` reports them, -1 where the
   drafter gives none; `gives_conf` (:1108); `destroy` frees `conf_h`. `src/ik2/ik2_draft.hpp` (:63-68).
   `src/ik2/ik2_main.cu`: `drafter_propose`'s `conf` parameter, -1 for a drafter on another GPU (:2086-2093).
   The drafts' tokens are the same with conf on and off (the score expression identical), and the target's answer
   cannot move: this is the drafter's head only.
2. **dcdc28723 - step 2: `SAGUARO_IK2_DRAFT_POLICY=prob`** (upstream e2981325a's rule + ccbdcbb73's learned
   take-over). New `src/ik2/ik2_conf_window.hpp`: the record (the judged drafts by confidence bin and position,
   greedy and sampled apart, the drafter's probability as the prior at weight 4) and the decision
   (`conf_choose`: the window ends where the next draft's expected token no longer pays its slot's time at the
   answer's own rate) as pure functions. New `tests/ik2_conf_window_test.cpp` (its CMake target beside
   ik2_plan_test's, CMakeLists.txt:1390-1392). `src/ik2/ik2_main.cu`: the policy parses `prob` beside `geo`
   (:8600-8604); the conf block in `SpecCtl` (:8780-8915) - the record, the warm start (`SAGUARO_IK2_DRAFT_START`,
   default 1 off AMD and 0 on it, per ccbdcbb73's `MAYA_USE_HIP` split), `SAGUARO_IK2_DRAFT_LEARN` (16), the
   take-over (`conf_live`: once every bin holding a tenth of the judged drafts or more has LEARN of them, greedy
   and sampled each on their own record) and at it the costs become the rule's (`split`: the plain token as
   measured, the windows without the drafter's step, the unmeasured widths by the measured ones' ratio);
   `choose()` / `pick()` read `wc(b)` (== `c[b]` until the split); `took_spec` gains the drafter's seconds, the
   confidences and the request's kind so the record learns from the by-position windows too (:8650-8672);
   `took_plain`'s first-measurement rescale is gated `conf_on && !warm` (:8641-8646, so the by_pos default keeps
   its old arithmetic - upstream applied it unconditionally because conf was their default); `spec_drafts`
   factored out of `spec_step` (:8998), `spec_step` gains `given_cf` / `cf_out` (:9020-9043); the serve loop's
   conf path (:16349-16370: the drafter drafts first, `choose_conf` sets the width, `c_given` carries both into
   `spec_step`), `took_conf` / `took_spec` dispatch with the rate's `lam_add` (:16384-16392), the plain step's
   `lam_add` (:16434), and the start's gate `sctl.conf_on = ... && adapt && drafter && g_drem.dev < 0 &&
   gives_conf(drafter)` (:15790). `src/ik2/ik2_draft.cu`: `want_conf` is read only under `POLICY=prob` (:848-855)
   - the by_pos default never pays the LSE partials.
3. **1362c14af - step 3: the rests and the short prompt, both opt-in** (upstream 4290624a4's REST + 41eba0443's
   TRUST and PFX_WIN). `src/ik2/ik2_main.cu`: `SAGUARO_IK2_DRAFT_REST` - the balance over about thirty drafting
   steps (`conf_net` 0.97/0.03, rests while below -0.15 of a drafting step's time; 1, 2, 4 .. N plain tokens, a
   step that won halving the rest, 4290624a4's final form) with `conf_result` / `conf_skip` (:8856-8885), called
   from `took_conf` (:8849) and from the step that drafted and gave no window (:16366), the skip in the serve
   loop's conf path (:16355); `SAGUARO_IK2_DRAFT_TRUST` - the drafting judged by what the answer really ran at
   (a stretch of 12 tokens and the request's longer run, both slower than plain tokens: 48 plain tokens of rest,
   four times as long after each further stretch that lost, one level back after a stretch that clearly paid) with
   `trust_skip` / `trust_add` (:8886-8915), fed at every conf window (:16389) and at the drafter's step that gave
   no window (:16435), the skip beside REST's (:16355); both rest states reset per request in `begin()`
   (:8689-8691). `SAGUARO_IK2_PFX_WIN` (:9708-9744): a prompt of 2 .. 96 tokens through the verify windows, 8 a
   window, under this tree's block-path gate (`(g_fast || g_off_dynamic) && g_block` where upstream has its
   `spec_path()`), `g_block_exact` required, the drafter's taps moved to the chunk's rows as upstream does; the
   answers' convention kept (the last row only: `argmax_out->assign(1, am.back())`, the last logits row appended).
   `docs/SETTINGS.md`: the four rows (:285-288 - `DRAFT_POLICY`/`DRAFT_CONF`, `DRAFT_START`/`DRAFT_LEARN`,
   `DRAFT_REST`/`DRAFT_TRUST`, `PFX_WIN`).
4. **95c86683c - step 1's card check**: `tests/ik2_kernels_test.cu`'s argmax_gemv_i8 case (:3346-3398) now reads
   the conf - the probability of the token taken against the host's doubles over the same logits (greedy, and a
   sampled draft's noise taken off again; a near-tie flip leaves no single probability to hold), the LSE merge
   mirrored on the host. Compiled for sm_75 here; run on a card by the manager.

## Fidelity record (the port, by hand, into this tree's layout and names)

- Ported: e2981325a's kernel side and rule, 0062fec17's array form (the conf partials live in `g_argmax_v`'s own
  rows - no device variable more), ccbdcbb73's warm start and take-over, 4290624a4's REST balance (its final form),
  41eba0443's TRUST and PFX_WIN. aeda6bf35: its `MAYA_SHARED` for the conf partials is in; its ik2_draft.cu
  conversions were the draft-vocabulary launches, which are not ported (below).
- Not ported (the plan's steps do not name them): `IK2_DRAFT_VOCAB` / `_VOCAB_N` (the draft vocabulary - hence
  `argmax_gemv_i8` and `argmax_conf_kernel` carry no `ids` parameter; the gumbel key stays the row), `IK2_SPEC_LOG`
  (the per-step log - hence no `handed` counter and no H line at the handover), `IK2_DRAFT_PROF` and 95a8c39e8's
  block reuse (`blk.live` / `best_conf` / `fresh_value` / `resting` / `block_done` / `vf`): upstream's later commits
  replaced the per-step `conf_result` with 95a8c39e8's per-block `block_done`, so this port keeps the 4290624a4
  per-step form the plan names. Upstream's `conf_steps` / `conf_plain` / `conf_idle` (fed only to that blk logic)
  and `tr_strike` (dead upstream too) are dropped.
- Adaptations to this tree: `want_conf` is gated on `POLICY=prob` at load (upstream's conf was on by default
  because their default rule was conf; here the default is by_pos and must not pay); the plain-token first
  rescale is gated `conf_on && !warm`; `took_conf` keeps this tree's `SAGUARO_IK2_DRAFT_BACKOFF` gap update that
  `took_spec` has; PFX_WIN's `spec_path()` became the block-path gate above (this tree has no `g_off_draft` /
  `g_lane` / `g_kv_streaming`); the conf path is wired into the serve loop (the requests) only - `decode_greedy`
  (`--drafting auto`'s trials) and the CLI's `--tokens` generation stay by_pos, as upstream wires its request loop
  only; the lookup's windows feed the rate (`lam_add`) as ccbdcbb73 does.
- Names: every new switch is `SAGUARO_IK2_*`; the rule is the third value of the existing
  `SAGUARO_IK2_DRAFT_POLICY` (default and `geo` unchanged, `prob` new).

## The two audits the plan asks for

- **Drafting never changes the target's answer; the verify path is untouched.** The diff hunks between the base and
  HEAD touch: the includes, `drafter_propose` (a parameter), `SpecCtl` (the decision), `spec_drafts` / `spec_step`'s
  drafting section, `forward()`'s new early branch (PFX_WIN, opt-in, before `wl_back`), the serve loop's step
  selection and its records. `fast_block`, `fast_token`, `exact_rows`, `block_rollback`, `spec_step`'s verification
  body and the whole chunk path have no hunk. The kernel change is the drafter's head only (`argmax_gemv_i8` has one
  caller, ik2_draft.cu:1053), and its score expression is algebraically the old one, so the drafts' tokens do not
  move; the conf path changes only `B` / `src` (which drafts get verified as one window - the window verifies
  exactly); REST / TRUST change only when the drafter rests; PFX_WIN routes prompts through the exact window
  (`g_block_exact` required, the rows the one-token path's to the bit - the tree's own `SAGUARO_IK2_WINDOW_CHECK=n`
  compares them). With every new switch at its default the decisions are bit-identical to the base: `conf_live`
  returns false at once (`conf_on` false), `split` false (`wc == c`), `cf` null (no record), `want_conf` false (no
  LSE work, no conf kernel), `conf_rest` / `trust_on` / `pfx_win` 0; what runs additionally is inert host-side
  bookkeeping (the `lam` rate's decayed sums, the cf arrays' -1 fills, the per-request resets).
- **Defaults**: `SAGUARO_IK2_DRAFT_POLICY` unset = by_pos; `DRAFT_CONF` on but unread off `prob`; `DRAFT_START`
  warm (1 off AMD, 0 on it) but inert off `prob`; `DRAFT_LEARN` 16; `DRAFT_REST` / `DRAFT_TRUST` / `PFX_WIN` 0.

## Files

- `src/ik2/ik2_kernels.cu`, `src/ik2/ik2_kernels.cuh` - the conf partials and the kernel (step 1).
- `src/ik2/ik2_draft.cu`, `src/ik2/ik2_draft.hpp` - the drafter carries and reports them (step 1, 2's gating).
- `src/ik2/ik2_conf_window.hpp` (new) - the record and the decision, pure.
- `src/ik2/ik2_main.cu` - the policy, the conf block, the serve loop, PFX_WIN (steps 2, 3).
- `tests/ik2_conf_window_test.cpp` (new), `CMakeLists.txt` - the CPU test and its target.
- `tests/ik2_kernels_test.cu` - the kernel test's conf arm (the card batch's).
- `docs/SETTINGS.md` - the four rows.

## Tests run here, and their results (CPU-only, one at a time)

1. **The CUDA sm_75 build** (the plan's named build): a new `scratch/build-bl48-cuda`, CUDA 13.1's nvcc,
   `-DCMAKE_CUDA_ARCHITECTURES=75`, the pinned llama.cpp (3cf03257f2, third_party/ggml/VERSION.txt) depth-1-fetched
   to `scratch/llamacpp` and passed as `-DMAYA_GGML_DIR`, every build at `nice -n 19`. `saguaro-ik2`,
   `ik2_kernels_test` and `ik2_conf_window_test` all built, rc 0, at every step (step 1: 1643e1295's tree; step 2;
   step 3; and the final state - the last pass reports every target up to date). Warnings: 9, all the pre-existing
   unused-symbol kind (`g_apu`, `Shards::num`, `split_lane_asked/ok`, `split_order_lane`, `K`, `kFaRawQ4`,
   `q2_dot4`, `fp4_dot4`), none from the changed regions; one intermediate warning (the unused `kCB` of my first
   cut) was removed before the commit. No new warnings at any step.
2. **`ik2_conf_window_test`** (the plan's named CPU test): standalone `g++ -std=c++20 -O2 -Wall -Wextra` clean and
   the binary run - `ik2_conf_window_test: ok`, rc 0 (42 assertions: the bins' edges; the prior (no record: the
   probability itself, capped); the judged counts' bins, positions and decays; greedy and sampled apart; the learned
   record lifting low confidences and choosing the widest window; the take-over's condition (empty, one bin, a small
   second bin under a tenth); the width's economics - sure drafts widest, unkept drafts plain, the window ending
   where the drafts stop paying, one draft capping at 2, a 10x rate leaving nothing paying, dear windows plain).
   Run again from the build dir after the last commit: ok. (The first cut of the test failed 6 assertions - my own
   expected values, not the header's: the decay applying per addition within a call, the float promotions, and one
   mispriced window case; the header's arithmetic matched upstream throughout. Fixed in the test, same commit.)
3. **`ik2_kernels_test`**: built for sm_75 (the conf arm compiles); NOT run - it needs a card (the manager's batch).
4. **The HIP syntax check**: not possible here - mangonel has no ROCm (`hipcc` absent, no HIP env). The manager's
   batch below carries the exact commands (the build + `tools/hip_syntax_check.py` on a ROCm host).
5. No GPU run, no engine run, nothing outside the worktree (the llama.cpp fetch landed in `scratch/`, the builds in
   `scratch/`).

## The manager's card batch (the plan's "mangonel Inkling gpu01 pair or mortar; solo decode tok/s + acceptance,
## policy prob vs by_pos, 3 prompts (code/prose/chat), greedy identical. Default-on only after that", est 5-6 h)

Nothing here touches a GPU from this worktree. `<build>` below is a build of this branch; on mangonel the T4s are
sm_75 (the build above's arch). The model and drafter are the tree's defaults (tools/ik2/t4_check.py's MODEL; the
setup fetches the drafter beside the model, tools/ik2/download.json):

```
M=models/Inkling-2-Mini-UD-Q4_K_XL/Inkling-2-Mini-UD-Q4_K_XL.gguf
D=models/Inkling-2-Mini-UD-Q4_K_XL/drafter/dspark-Inkling-2-Mini-Q8_0.gguf
```

1. **The kernel test on a card** (mangonel's T4 or mortar's AMD card; each check exits non-zero on any differing
   bit):
   ```
   <build>/ik2_kernels_test        # expect: "all passed" - including the two new conf checks
                                   # ("argmax_gemv_i8 with conf, the greedy probability" / "... a sampled draft's
                                   #  probability": the probability of the token taken against the host's doubles)
   ```
2. **The HIP build + the syntax check** (mortar; the plan's "HIP syntax"; this host has no ROCm):
   ```
   cmake -B scratch/build-hip -S . -GNinja -DCMAKE_BUILD_TYPE=Release \
       -DMAYA_ENABLE_HIP=ON -DMAYA_ENABLE_CUDA=OFF -DMAYA_PREFILL_MMQ=ON -DMAYA_NATIVE_EXPERTS=ON \
       -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_HIP_COMPILER=/opt/rocm/bin/hipcc \
       -DCMAKE_PREFIX_PATH=/opt/rocm -DMAYA_GGML_DIR=<the setup's llama.cpp dir>
   nice -n 19 ninja -C scratch/build-hip -j 4 ik2_kernels saguaro-ik2 ik2_kernels_test ik2_conf_window_test
   python tools/hip_syntax_check.py --rocm /opt/rocm --arch gfx1201 \
       src/ik2/ik2_kernels.cu src/ik2/ik2_main.cu src/ik2/ik2_draft.cu
   ```
   (the setup's own HIP recipe - saguaro.py's `compile_engine_hip` - writes the same configure lines. On an AMD
   build the warm start is off (`kWarmStart` false under `MAYA_USE_HIP`): `POLICY=prob` runs from a start's first
   token there, as upstream measured - the take-over path is the CUDA arm's.)
3. **Solo decode tok/s + acceptance, policy prob vs by_pos** (mangonel, one T4 - "solo"; bench.py is greedy through
   the engine protocol, sets `SAGUARO_IK2_STATS=1` itself, and writes its records to `--out`):
   ```
   tools/ik2/bench.py --build <build> --gpus 0 --ctx 32768 --depths 0 --gen 512 --label bl48-by_pos \
       --arg=--draft --arg=$D --arg=--drafting --arg=on --out scratch/bl48-by_pos.jsonl
   tools/ik2/bench.py --build <build> --gpus 0 --ctx 32768 --depths 0 --gen 512 --label bl48-prob \
       --arg=--draft --arg=$D --arg=--drafting --arg=on --env SAGUARO_IK2_DRAFT_POLICY=prob \
       --out scratch/bl48-prob.jsonl
   tools/ik2/bench.py --build <build> --gpus 0 --ctx 32768 --depths 0 --gen 512 --label bl48-prob0 \
       --arg=--draft --arg=$D --arg=--drafting --arg=on \
       --env SAGUARO_IK2_DRAFT_POLICY=prob --env SAGUARO_IK2_DRAFT_START=0 --out scratch/bl48-prob0.jsonl
   grep speculative /tmp/ik2-bench-bl48-*.log    # the acceptance: "N windows, M of K drafts accepted"
   ```
   The decode tok/s is bench.py's own figure per arm (depth 0 = the answer's own length, solo); the acceptance is
   the engine log's `speculative:` line per arm. The `prob` arm is the warm start (by_pos until the record has
   learned - with 512 tokens the handover lands inside the run), `prob0` the rule from the first token. bench.py
   claims the cards through `/tmp/gpu-status` (`IK2_NO_CLAIM=1` for a runner that holds them).
4. **The 3 prompts (code/prose/chat), greedy identical across the arms** - the engine wire with the model's own
   template (the plan's check; the tree's exact window says the tokens are the same with drafting or without,
   INKLING2.md's gate paragraph, and `SAGUARO_IK2_WINDOW_CHECK=16` on any arm compares the first windows with the
   one-token path row for row):
   ```
   cat > scratch/bl48_prompts.py <<'EOF'
   # the plan's three prompts through the engine wire, greedy, one arm per run:
   #   python3 scratch/bl48_prompts.py <build> <arm> [K=V ...]  -> scratch/bl48-<arm>.txt / .log
   import sys
   from pathlib import Path
   sys.path.insert(0, "tools")
   sys.path.insert(0, "tools/ik2")
   import t4_check as TC
   import strata_tokenizer as ST

   build, arm = Path(sys.argv[1]), sys.argv[2]
   env = TC.env_for([0])
   for kv in sys.argv[3:]:
       k, _, v = kv.partition("=")
       env[k] = v
   M = "models/Inkling-2-Mini-UD-Q4_K_XL/Inkling-2-Mini-UD-Q4_K_XL.gguf"
   D = "models/Inkling-2-Mini-UD-Q4_K_XL/drafter/dspark-Inkling-2-Mini-Q8_0.gguf"
   args = ["--model", M, "--serve", "--max-context", "32768", "--gpus", "1"]
   if arm != "off":
       args += ["--draft", D, "--drafting", "on"]
   else:
       args += ["--drafting", "off"]
   env["SAGUARO_IK2_STATS"] = "1"
   eng = TC.Engine(build / "saguaro-ik2", args, env, Path("scratch/bl48-%s.log" % arm))
   if eng.until(lambda l: l.startswith("READY "), 900) is None:
       sys.exit("the engine did not come up")
   tok = ST.Tokenizer.from_gguf(M)
    prompts = {
        "code": TC.chat_prompt("Write a Python function that merges two sorted lists, with a docstring and a test."),
        "prose": TC.chat_prompt("Write a short story about a lighthouse keeper's last night."),
        "chat": TC.chat_prompt("Explain what a B-tree is and when to use one."),
    }
   with open("scratch/bl48-%s.txt" % arm, "w") as out:
       for name, p in prompts.items():
           r = eng.gen(tok.encode(p, parse_special=True), 256, 900)
           if r is None:
               sys.exit("no answer to " + name)
           toks, n_prompt, p_ms, d_ms, reason = r
           out.write("%s %d %.1f %s\n" % (name, len(toks), d_ms, " ".join(map(str, toks))))
           print("%s: %d tokens in %.0f ms" % (name, len(toks), d_ms))
   eng.close()
   EOF
   python3 scratch/bl48_prompts.py <build> off
   python3 scratch/bl48_prompts.py <build> by_pos
   python3 scratch/bl48_prompts.py <build> prob SAGUARO_IK2_DRAFT_POLICY=prob
   python3 scratch/bl48_prompts.py <build> prob0 SAGUARO_IK2_DRAFT_POLICY=prob SAGUARO_IK2_DRAFT_START=0
   # greedy identical: every arm's token lists the same, prompt by prompt
   for p in code prose chat; do
       grep "^$p " scratch/bl48-off.txt | cut -d" " -f4- > scratch/bl48-ref-$p.ids
       for a in by_pos prob prob0; do
           grep "^$p " scratch/bl48-$a.txt | cut -d" " -f4- | cmp -s - scratch/bl48-ref-$p.ids \
               && echo "$p $a: identical" || echo "$p $a: DIFFERS"
       done
   done
   ```
    (the engine's own `--gpus 1` is the card count; `TC.env_for([0])` pins card 0. All three prompts are one user
    turn at effort 0 in the model's template - `TC.chat_prompt` is tools/ik2/t4_check.py's render of it - the three
    questions the plan's code / prose / chat. Any DIFFERS is a finding: with the exact window the rows are the
    one-token path's to the bit, and INKLING2.md says the tokens are the same with drafting or without -
    SETTINGS.md's GLM section records near-tie flips on engines whose window rows are NOT bit-exact, which ik2's
    are, by its own WINDOW_CHECK.)
5. **The opt-in switches smoke** (decision only - the tokens must stay the arms' above):
   ```
   python3 scratch/bl48_prompts.py <build> rest SAGUARO_IK2_DRAFT_POLICY=prob SAGUARO_IK2_DRAFT_REST=8 \
       SAGUARO_IK2_DRAFT_TRUST=1
   python3 scratch/bl48_prompts.py <build> pfx SAGUARO_IK2_PFX_WIN=1 SAGUARO_IK2_DRAFT_POLICY=prob
   grep speculative scratch/bl48-rest.log    # the rests: fewer windows, the same tokens
   ```
   (the `pfx` arm's prompts are all under 96 tokens, so each runs through the verify windows; compare its token
   lists with `prob`'s - identical, PFX_WIN moving the prompt through the exact window. The `rest` arm: REST 8
   and TRUST 1 on, prose at ~1.8 drafts a step - the rests may fire; the tokens stay.)
6. **Default-on only after the batch** (the plan's gate): the defaults stay as they are until 3-5 above pass on a
   card - `by_pos` default, the rests and PFX_WIN off. Flipping `SAGUARO_IK2_DRAFT_POLICY`'s default (or the
   setup's writing `prob`) is a separate change on the manager's word.

## Open questions

1. **The take-over's timing is unmeasured here.** The warm start hands over on counts alone (LEARN 16 in every bin
   holding a tenth or more) - upstream measured "some tens of steps" where the drafter is followed at every step.
   The card batch's `prob` arm (warm) against `prob0` (from the first token) is the measurement; if the handover
   lands too late or costs too much on the T4s, `SAGUARO_IK2_DRAFT_LEARN` is the dial.
2. **PFX_WIN's final-tap rows for non-final windows are stale - upstream's own shape.** A kNone window returns
   before the head, so it writes its layer taps but not the final tap; the moved rows of the final-tap plane for
   the prompt's first positions hold what was there before. The drafter's context for those positions then mixes a
   stale final hidden - the drafts of the first answer after such a prompt can degrade; the target's answer cannot
   (the verify is exact). Ported as upstream wrote it (41eba0443 and ccbdcbb73 are identical here); if the card
   batch's `pfx` arm shows draft-acceptance loss on prompts over 8 tokens, the fix is upstream's to make (a window
   that writes its final tap, or PFX_WIN limited to T <= 8).
3. **The conf path is wired into the serve loop only** (as upstream wires its request loop): `decode_greedy`
   (`--drafting auto`'s trials) and the CLI's `--tokens` generation keep the by_pos rule whatever the policy. The
   trials therefore measure the by_pos rule's speed even under `POLICY=prob`; if the setup's auto-choice should
   measure the policy too, that is a follow-up.
4. **Not ported, by the plan's steps**: the draft vocabulary (`IK2_DRAFT_VOCAB`), the per-step log
   (`IK2_SPEC_LOG`, with the handover's H line), 95a8c39e8's block reuse + drafter profile (`IK2_DRAFT_REUSE`,
   `IK2_DRAFT_PROF`, `block_done`'s per-block rests - this port keeps 4290624a4's per-step `conf_result`). Each is
   a clean later port if the plan's series is ever extended; the RECORD and the decision (the hard half) are here.
5. **The HIP arm's `kWarmStart` is false** (upstream's AMD measurement: the rule from a start's first token). On
   mortar the card batch exercises the rule itself, not the warm start; the take-over is the CUDA arm's (and the
   CPU test's).
6. **The CHANGELOG line for 1.4 is not written** - the plan does not ask for one and the house puts it at merge.
7. **The plan's base reference (787351163) is stale** against the branch point (52b91c6c8, saguaro/dev tip) - as
   bl47's Q8 recorded; the upstream series' commits (e2981325a .. ccbdcbb73) are not ancestors of this branch and
   were ported by hand, never merged.
8. **`g_drem` (the drafter on another GPU)**: `conf_on` is gated off it (upstream's gate), so a split / remote
   drafter runs by_pos; `drafter_propose` fills the confs with -1 there. Unexercised by the batch (one card).