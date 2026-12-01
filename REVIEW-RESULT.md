# REVIEW-RESULT - E1 (1.2.6) ERNIE-5.5-Flash on saguaro-ds4 (round 2, the fix round)

**MERGE-WITH-NITS** - every round-1 BLOCKER and HIGH is fixed and verified in the tree and in the
artifacts, the engine builds, the plan's four test modules pass (re-run here, one at a time), the
generated file holds, and the OFF paths hold. What is left is three NITs and the INFOs the report
already records; none of them is a code change this merge needs. The card run on mortar stays the
first real exercise of the ERNIE path, as the report says.

Reviewed: `git diff fba6d7e02..HEAD` (18 commits: step 1, the `pr-1360` merge `24a6decc6`, step 2b,
step 3, the round-1 review, and its fix round `f46e07a8c`..`58ba15478`). Everything below re-checked
against HEAD, not against the FIX-REPORT's words.

## Round-1 findings - all closed

1. **Fixed, verified** - `f46e07a8c` commits the `}` at `src/ds4/ds4_model.cu:3878`: the `for (r < 3)`
   body ends before `return true;` as in both parents, so an expert read pulls all three matrices
   again. The compiler agrees: `ds4_model.cu.o` is newer than every `src/ds4` change
   (obj 14:47 > last source write 14:34/commit 14:39) and `ninja -n saguaro-ds4` now lists only the
   build-id stamp and its re-link. `scratch/c-sm75-e1/saguaro-ds4` (53 MB, 15:21) and
   `scratch/fix/build.log` (no diagnostics) exist.
2. **Fixed, verified** - `3a9f0067a`: `layer_state()` at `ds4_model.cu:7931`, called from the ERNIE
   branch at `:7957`; the helper is byte-equal to `ed83c7f91:7209`'s and allocates what the
   non-ernie inline block (`:8040-8052`) does, its last `dalloc` just returned instead of checked.
   The ERNIE `continue` no longer skips an undefined call.
3. **Fixed, verified** - `f3f223edf`: `grep remote_part\|part_from` over `src/ds4/*.{cu,cpp,hpp}` is
   empty; the guard clause that referenced the part-rig our fork does not carry is gone.
4. **Fixed, verified** - `d46192e4b`: `mla_kvb` converts through `maya::kernels::bf16_from_f32`
   (`ds4_model.cu:24392`, `include/maya/kernels/bf16_bits.hpp:31`), same round-to-nearest-even;
   `f32_to_bf16` appears nowhere. INFO kept: our helper lacks upstream's NaN-quieting branch
   (`ed83c7f91:346-351`) - immaterial for `e4m3_host(w) * scale`, finite by construction.
5. **Fixed, verified** - the build above; `bash scratch/fix/hip_syntax_check.sh` re-run here: **rc=0**
   (`ds4_ernie_rx.cu` under `MAYA_USE_HIP`/`MAYA_DS4_IQ_ONLY` through `include/maya/hip_compat` over
   `scratch/hipstub`); the report's step 2b/3/4/5 sections exist, and the step-4 note checks the
   agreement the step-1 map demanded: the elastic pool's units stay per-conversation ckv/ik
   (`:1837-1851`), the MLA rows are whole-context `dalloc`s into `d.caches` (`:24442-24443`), and
   `slot_keep` carries them in the new section (`mla_slot` `:11837`, size `:11856`, restore check
   `:12127` - all three consistent with `mla_row_b()` `:11836`). The hipcc device pass staying
   ROCm-side is said in REPORT §5.
6./7. **Fixed, verified** - the setup writes `--tp 1` and no `--threads` (`saguaro.py:7372`,
   `keep_args` list `:7379-7380`); `ernie_supported` clamps `tp != 1` at `ds4_model.cu:24307-24311`
   (whole-line stderr print), called at `:4169` - inside `load()` after `pk.load`/`g.from` and
   **before** devices are picked and groups formed, so the clamp is seen everywhere; the group-width
   clamp at `:4403` can only lower `tp`, so it survives, and the `load_dense` guard `:7953-7956`
   stays as the backstop. The clamp-not-refuse choice is right: a one-GPU config that names no
   `--tp` loads today through the group-width clamp, and refusing it would break working configs.
   `--prefill-chunk` staying is correct too - `layer_chunk_ernie` is defined at `:20172` and
   dispatched at `:20206`, and the stale upstream comment was fixed (`ed606680a`).
8. **Fixed, verified** - `docs/MODELS.md:39, 297` now tell DeepSeek's own story (engine compiles for
   HIP, gfx1201 checked; no AMD run of the ERNIE path measured) beside the measured side card, and
   the HIP syntax check that was the condition for keeping AMD in the UI offer ran (5).
9. **Fixed, verified** - `docs/ERNIE55.md:44` names `SAGUARO_DS4_SLOT_KEEP`, on by default
   (`src/ds4/ds4_main.cpp:883`, `docs/SETTINGS.md:1821`).
10./11. **Done** - tree clean at review time; the four plan-named modules re-run here, one at a time
    (run log below). Coverage gaps stay as REPORT §5 states them, with one NIT below.
12./21. **Done** - the `token_only_end` comment records the ERNIE exception without changing behaviour
    (`serve/server.py:6695-6706`); `docs/ERNIE55.md:5` cites #1360 and the changelog line always did.

## NITs (none blocks the merge)

1. **`serve/test_server.py:3928` sits above two test classes** (`AllowNetworks` `:3932`,
   `NetworkSettings` `:3975`): `python -m serve.test_server` runs **199** tests, and only
   `python -m unittest serve.test_server` runs the full **213** (both all-green here). Pre-existing -
   the file is untouched by this diff - but the report's "213 OK" is only reproducible with the
   second form; worth knowing before the next person re-runs it. Moving the `__main__` block to EOF
   is a one-line fix for whenever the file is next touched.
2. **The CPU-lane SiTU branch is host-testable and untested.** `iq_cpu_gate_up`'s
   `kIqActSitu` path (`src/ds4/ds4_iq_cpu.cpp:1123-1144`) is pure host code, but
   `IqCpu::act` stays 0 in `ds4_iq_host_test` (`src/ds4/ds4_gguf_cpu.hpp:28-35`), so nothing runs
   its epilogue offline. The FIX-REPORT's reason ("the kernels need a device") holds for the CUDA
   half but not for this one; a host test comparing it against a `tanh/sigmoid` reference needs no
   GPU. Not asked for by the plan; a line for the card-run round.
3. **The step-5 build reused `scratch/c-sm75-e1` instead of a new dir** (plan: "a NEW scratch/ dir").
   Justified and said in FIX-REPORT §5: a fresh configure re-runs FetchContent, and the plan itself
   forbids downloads. Recorded so the deviation is a decision, not an oversight.

## INFO (state as merged; 4, 6 and 7's substance is already in REPORT §2)

4. `src/ds4/ds4_kernels.cu:1035-1036`: `compress_kernel` stores `score + (ape ? ape[..] : 0.0f)` for
   every pack; a `-0.0f` in a persisted state reads back `+0.0f` (softmax and values identical).
5. `src/ds4/ds4_gguf.cu:1984` now passes `two_pass = true`: a hypothetical non-ernie pack of mixed
   low-bit gate/up types is no longer refused in `iq_args` but fails one step later in
   `ds4_iq::set_gate_up` on `graw == nullptr` (`src/ds4/ds4_iq.cu:2508` -> `fail("... not covered")`).
   Error either way, no crash path, and no pack in this fork splits gate from up; fine as is.
6. `src/ds4/ds4_gguf.cu:1662`'s `c0 % 128 == 0` scale-view assumption is upstream's and latent
   (nothing builds unaligned FP8 views) - left, as round 1 said.
7. Slot geometry is self-consistent and version-fenced: `slot_bytes` `:11856` = save `:11934-11940`
   = restore check `:12127-12134`, all keyed on `l.mla`, which only a pack with `mla_layer_ids` -
   which no existing pack has - ever sets.
8. The two E4M3 decoders agree bit for bit: `e4m3_host` (`ds4_model.cu:24343-24347`, ldexp form) and
    `e4m3_value` (`ds4_gguf.cu`, exponent-bias form) give the same F32 for all 256 bytes' values
    (the two NaN patterns decode to 480 in both; the kernel's comment notes a checkpoint holds
    none).

## OFF-path check (feature off) - clean

Every branch in shared code sits behind a flag no existing pack or template sets:
`g.ernie` (`Geo::ernie` from the pack), `g.edim()` (= `dim` unless ernie, `:593`), `l.mla`
(`:1076`, needs `mla_layer_ids`), `m.fmt == kFmtF8` (no `kFmtF8` at base, so the dense F8 route
takes only previously-refused packs), `g_act == kActSitu` (`ds4_gguf.cu:1570/1575`, set only by
`set_expert_act` in `ernie_supported` (`ds4_model.cu:24315`, ernie packs only) and in the side
card's own configure (`ds4_ernie_rx.cu:99`, itself ernie and opt-in)), `iq_args`' `two_pass`
(default false), `act_out`/`act_split`'s new defaults (old values keep the old act exactly),
`Model::eos()` returning `"1"` for every non-ernie pack (`:26051`) with `ds4_main.cpp:4820`'s
`eos.empty()` fallback. Python: `ChatTemplate.ernie` / `maya_quants.ernie_key` gate every new
branch (`serve/frontend.py:84-144`, `serve/server.py:3602/3622/6708`, `serve/models.py:902/975`);
`strata_tokenizer.py` only adds the `ernie5` scheme; `lib.js` adds one `NAME_WORDS` entry. Apart
from INFO 4 (a sign bit), the non-ernie paths compute what they computed at `fba6d7e02`.

## Brief items - each verified at HEAD

- **Locks/threads/stdout**: the diff adds no mutex/`lock_guard` to `ds4_model.cu`/`ds4_main.cpp`;
  the RX side card is byte-identical to what round 1 audited (one job in flight, release/acquire
  pair, `RxStop` joins before the contexts go, every new line a whole stderr write) and nothing
  touched it since the merge. The new `--tp` clamp line is one `fprintf(stderr)`.
- **Generated file**: `serve/qfn_engine.py` is not in the diff; `tools/saguaro/extract_qfn_engine.py`
  re-run here leaves it byte-identical (153 definitions) and `git status` stays clean;
  `engines/qfn/` is untouched by the whole diff.
- **Upstream's added files**: all eight byte-identical to `pr-1360`
  (`serve/ernie55_encoding.py`, `serve/test_ernie55.py`, `tools/ds4/{pack_ernie55.py,ref_ernie55.py,
  ernie55_chat_template.jinja,build_ernie_rx.sh}`, `src/ds4/ds4_ernie_rx.{cu,h}`): zero-line diffs
  re-run here. Only docs and the wiring were ours; step 2b's own files (`download_ernie55.json`,
  `LICENSE.ernie55`, the setup and page entries) are ours by right.
- **No paths outside the repo, no secrets**: the diff's only absolute path is
  `${ROCM_PATH:-/opt/rocm}` in `tools/ds4/build_ernie_rx.sh` (upstream's); `api_key` handling only
  carries a user's existing value as the other families do; `download_ernie55.json` pins nothing yet
  (empty `files`, said so) and carries no hashes pretending to be real.
- **Licence**: `LICENSE.ernie55` is Apache 2.0 per the HF card, as the plan required; no logo
  upstream, and `serve/web/lib.js` adds the name word only - correct.

## Run log (one at a time, all inside the worktree, no GPU, no servers, no downloads)

- `serve.test_ernie55`: **8 OK**. `serve.test_server`: **213 OK** (`python -m unittest`;
  `python -m serve.test_server` gives 199 - NIT 1).
- `scratch/c-sm75-e1/ds4_iq_host_test`: **ALL OK (0 failed)**; `ds4_cpu_prepare_stub_test`: **OK**
  (both current with the tree: `ninja -n` says no work to do).
- `ninja -C scratch/c-sm75-e1 -n saguaro-ds4`: only the build-id stamp + re-link pending - the
  committed tree's `ds4_model.cu` is the one that compiled.
- `bash scratch/fix/hip_syntax_check.sh`: **rc=0** (re-run).
- `tools/saguaro/extract_qfn_engine.py`: byte-identical, tree clean.
- `ds4_gguf_test` (compiles `ds4_gguf.cu`/`ds4_iq.cu`) needs a GPU - the card run, as REPORT §5 says.
