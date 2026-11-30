# Review - MP1 Metal parallel audit (`git diff 097e5758b..7db47ea9`)

**MERGE-WITH-NITS**

Scope: the diff is one file, `REPORT-mp1-metal-parallel-audit.md` (+403), exactly what the plan
(`PLAN-mp1-metal-parallel-audit.md`) asked for - a read-only audit, "No code changes, no GPU".
No code was touched, so the brief's OFF-path, locks/threads/stdout and `serve/qfn_engine.py`
generator checks are N/A and hold by construction (the extract is unchanged; its
generation header `serve/qfn_engine.py:1-4` is intact). The plan names no test module, so none
was run here or by the coder - consistent. No secrets, no out-of-repo paths in the diff; the
commit message carries no attribution trailers. The force-add of the git-ignored report
(`.git/info/exclude`, not a tracked file) is disclosed in the commit message and changes no
tracked file.

All four plan deliverables are present (§3 blockers, §4 phased plan, §5 memory + elastic K/V,
§6 off-Mac/Mac test split). I re-checked ~110 `file:line` anchors across the report against
this tree; all resolve to the code quoted except the findings below. The §5 arithmetic
(113.25 MB GDN at `engines/qfn/metal/src/engine/window.cpp:575`, 8.8 MB conv histories
576-577, 0.37 MB PLE 538, 1056 B/token x 12 QSA layers = 3.32 GB virtual at 256K from
579-588, ~122 MB second-ConvState) recomputes exactly. Cited commits `7aee4a31d`, `d2ac2bcae`,
`f7f654685`, `466962d1b` exist with the quoted messages. Load-bearing structural claims verify:
`g_the_window` (`window.cpp:2623-2630`), window-internal state vs dead `SessionState`
(`window.cpp:5-9`), solo handovers (`verify.cpp:2992,3467,3537` + `4742`) vs the batch trio with
none (`verify.cpp:3612,4104,4222`), `slot_ss` (`verify.cpp:1249`), one-row-per-slot scheduler
(`generate.cpp:15323,15408,15465`), no Metal arm in the `--batch` gate (`generate.cpp:5999-6005`),
VMM compiled out (`engines/qfn/src/core/vmm.cpp:4`), `kVerifyMaxT=8`
(`engines/qfn/include/strata/kernels/verify_kernels.hpp:21`) = `MAXT=8` (`window.cpp:55`),
`wcache_` keyed without slots (`window.cpp:1134-1135,286-291`), one `mtp`/`g_window`
(`window.cpp:2702-2728` + `engines/qfn/src/core/mtp.cpp:273-283`), macos.yml building maya-metal
only (`.github/workflows/macos.yml:72-84`), and every §6 test file exists.

## Findings by severity

### Medium

1. **§3 B4 overstates "every ... stub ... `_Exit(86)`" and misplaces the "batched commit
   kernels" call sites** (REPORT:168-176).
   - Three of the listed "stubs" do not stop the engine: `gdn_commit_layers`
     (`engines/qfn/metal/src/engine/stubs_144.cpp:26-27`) and `qsa_block_scores_slots` /
     `qsa_decode_attn_slots` (`stubs_144.cpp:60-63`) `return false` - a designed decline
     ("nothing launched: keep the per-layer loop", `stubs_144.cpp:27`; the per-row fallback at
     `engines/qfn/src/core/verify.cpp:1933,1942`), exactly as the header comment at
     `stubs_144.cpp:58` says. The per-row fallback then dies on real stubs
     (`stubs.cpp:299,301,302`), so the conclusion survives - but a P2 implementer told the slots
     variant "exits" would mis-read the decline contract they must mirror.
   - The call anchor given for "the batched commit kernels `gdn_commit_layers` /
     `native_qsa_indexer_append_steps_layers` (`stubs_144.cpp:26/28`, `verify.cpp:2743/2772`)"
     is inside `Verifier::capture_commit` (`verify.cpp:2704`) - the **solo** commit graph, which
     the Metal build never records (`Verifier::commit` hands over at `verify.cpp:3537`). The
     batch commit capture is `capture_commit_batch` (`verify.cpp:3695`), and its stub hits are
     different kernels: `gdn_conv_commit` (`verify.cpp:3742`, stub `stubs.cpp:208`) and
     `gdn_step_norm_multi` (`verify.cpp:3749`, stub `stubs.cpp:215`), which B4 does not list.
     No listed batch blocker is invalidated: `record_window`'s batch branch exits first anyway
     (`gdn_conv_l2_multi`, `verify.cpp:1557` -> `stubs.cpp:209`).

### Nits

2. **§2 "stubs.cpp (generated, 256 stubs)"** (REPORT:102): `engines/qfn/metal/src/engine/stubs.cpp`
   defines 255 `missing()` stub bodies, not 256. (Generator: `engines/qfn/metal/tools/gen_stubs.py`.)
3. **§1/B2 anchor drift**: "`direct_slot_copy`, `generate.cpp:14136-14170`" (REPORT:160) - the
   lambda is `engines/qfn/src/program/generate.cpp:14149-14180`; 14136 is inside `try_next_line`.
   Relatedly "`struct BSlot` ... 13901-13953" (REPORT:57) - the struct ends at 13950.
4. **§2 heading "The three handover points"** (REPORT:105) introduces four bullets
   (decode window, prompt read, MTP drafter, checkpoints).
5. **§3 B8 wording**: "`elastic_slots_mode()` returns lean=1 on Metal" (REPORT:202) - it returns
   **0** unless `SAGUARO_ELASTIC_SLOTS` is set; 1 is the cap the Metal arm applies to any value
   (`engines/qfn/src/program/generate.cpp:234-241`). §5 (REPORT:321-322) states the cap correctly.
6. **§0 benchmark vintage**: the quoted M2 Max row (`docs/BENCHMARKS.md:29`) is measured on
   "Saguaro 1.2.4", while the report's frame is 1.2.6-dev (the 1.2.6 Mac numbers it quotes later
   are correctly sourced from `CHANGELOG.md:94-106`). Harmless, but worth a half-sentence.

## What is right and load-bearing (spot-verified)

- The CUDA/HIP batch-path description (§1) matches the code: `parallel_args`
  (`engines/qfn/serve/server.py:4077-4095`), `batch_slots` read (`server.py:1350-1352`), slot
  bookkeeping (`server.py:1369-1399`), `generate_batched`/`BGEN`/`pick_slot`/`_slot_holding`
  (`server.py:2375,2564,2980,2962`), `SLOT_LINES` (`server.py:938`), #1994 refusals
  (`server.py:2235-2238`), G10 keep (`server.py:2822-2833`), the engine INFO word
  (`generate.cpp:13396-13416`), `stage_batch` cell/backed checks (`verify.cpp:3949-3966`),
  doorbell loop (`verify.cpp:4150-4201`), `sample_rows` Philox counter (`verify.cpp:4269`),
  elastic-YARN/grow guards in `batch_step` (`generate.cpp:15340-15350`).
- The Metal-side blockers (§2/B1-B7) all check out, including `qsa.metal` one-sequence rows
  (`engines/qfn/metal/kernels/qsa.metal:40-43,104-125,163,195,285,352`), the single streaming
  handshake (`stream.h:9-12`, `window.cpp:296-327,1246-1248`), and the M-RoPE/RoPE single
  tables (`window.cpp:404,414-419,563-570`).
- B8 (the `--parallel`-on-Mac crash loop) is explicitly flagged as derived-but-not-run, and its
  chain (gate has no Metal arm -> slot carve through the compat shim -> `batch_slots=` INFO ->
  first stub in `stage_batch`/`capture_batch` -> `_Exit(86)`) is consistent with the code; the
  honest-degradation remedy (P0) is correctly anchored (`generate.cpp:6001`, `server.py:1352`).
- §6's split is right: every named Python suite exists, `batch_rows_test.cpp` is header-only CPU
  (`engines/qfn/tests/core/batch_rows_test.cpp:1-5`), `arena_budget_test.cpp:1-3` says "No GPU:
  plain arithmetic", and `engines/qfn/metal/CMakeLists.txt:18-20` indeed refuses non-Apple
  builds - so the CI-gap argument (B9) holds.

Verdict rationale: the diff is a plan-conformant read-only report; every substantive claim about
code was re-anchored here; the medium finding is a report-text accuracy issue about stub
behaviour (exit vs decline) and one misplaced call-site pair that does not change any blocker,
plan phase, or memory number. Fix the wording on the next touch of the report; nothing blocks a
merge.
