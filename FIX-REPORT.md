# FIX-REPORT - E1 (1.2.6) ERNIE-5.5 round 1 (`REVIEW-RESULT.md`)

One commit per finding where something changed; the rest say why not. After the round: the
engine builds (`scratch/c-sm75-e1/saguaro-ds4`), the plan's four test modules ran one at a time
(8 OK / 213 OK / ALL OK / OK), the tree is clean, and `serve/qfn_engine.py` stays generated
(extractor re-run byte-identical, no hand commits).

## BLOCKER

1. **Fixed** - `f46e07a8c`. The one-line `}` was already in the working tree at handoff; re-checked
   (both parents end the loop before `return true;`, so the read pulls all three matrices again)
   and committed: brace net base 0 = worktree = HEAD, and the whole file now compiles in the real
   build (finding 5), not only in a scratch copy.
2. **Fixed** - `3a9f0067a`. `layer_state()` restored above `load_dense` (now :7931, the call at
   :7957), as upstream wrote it - byte-equal to the inline state block of the non-ernie path
   (:8040-8050), which stays as it merged; the ERNIE `continue` needs the helper.
3. **Fixed** - `f3f223edf`. The `o.remote_part` / `o.part_from` clause dropped from
   `ernie_supported`: those members exist only in the part-rig that the merge message itself
   keeps out; `grep remote_part|part_from` is now empty in `src/ds4/`.
4. **Fixed** - `d46192e4b`. `mla_kvb` converts through `maya::kernels::bf16_from_f32`
   (`bf16_bits.hpp:31`, same round-to-nearest-even as upstream's private static; the header joins
   the kernel includes). The NaN-guard difference is immaterial here: the values are
   `e4m3_host(w) * scale`, finite by construction.
5. **Fixed, both halves** - `58b0e084c` (report) plus this round's build and check:
   - *Build:* `ninja -C scratch/c-sm75-e1 saguaro-ds4` now exists as a fact: `ds4_model.cu`
     compiled clean for `compute_75,sm_75` and the 53 MB binary linked (`scratch/fix/build.log`).
     It ran in the step-5 dir that already held the libs and `_deps` rather than a fresh one:
     a new configure would re-run FetchContent, and the plan forbids downloads. Re-running the
     target after the last commit costs only the build-id stamp (`ds4_main.cpp.o` + link): the
     `ds4_model.cu` object itself stays built.
   - *HIP check:* no `hipcc`/ROCm in this fence, so the check ran as `g++ -fsyntax-only` of
     `src/ds4/ds4_ernie_rx.cu` under the build script's own defines (`MAYA_USE_HIP`,
     `MAYA_DS4_IQ_ONLY`, hip_compat first on the include path) over a host-declarations stub of
     `hip/hip_runtime.h` - script `scratch/fix/hip_syntax_check.sh`, stub `scratch/hipstub`,
     rc = 0. What that does *not* cover is said in REPORT §5: hipcc's device pass, the kernels
     inside `ds4_gguf.cu`/`ds4_iq.cu` (the other two objects of `build_ernie_rx.sh`, and every
     engine `.cu`), and the engine-wide HIP build stay ROCm-box work, flagged for the card run.
   - *Report:* §2/2b/3/4/5 appended; the step-4 note computes the ernie 1M bill (the six MLA
     layers' `m_cache`+`m_ik`, 1408 B a token, 8.9 GB at 1M, whole-context buffers in `d.caches`
     at :24442-24443) and checks the agreement the step-1 map demanded: the elastic pool never
     sizes those rows (its units stay per-conversation ckv/ik, :1837-1851; the layers meet it
     only through `kv_ckv`/`kv_csc` :2525/:2528), and `slot_keep` carries them in the new MLA
     section (`mla_slot` :11837, sizes :11856) - so the two never fight over a position, and 1M
     needs the latent rows pool/RAM-tier-managed, which is written as the rule-consequence,
     not implemented, as the plan said.

## HIGH

6. **Fixed, both halves** - `dbc76a089` + `484977789`. The setup writes `--tp 1`; and
   `ernie_supported` takes `tp != 1` at the preflight. Chose *clamp-and-say* over the review's
   literal "check o.tp": refusing would break the config that is fine today - one GPU with no
   `--tp` at all runs under `Options::tp`'s default 2 and loads after the group-width clamp,
   which happens after `ernie_supported`; a refusal would fail the very default configs the
   card-test PC may write. The engine prints `--tp N -> 1 (one GPU a layer)` and the load_dense
   guard (:7953-7956) stays as the backstop. `tp_keepable`/old-config `--tp` no longer override
   the written 1 for this model.
7. **Fixed** - `ed606680a`. `--threads on` is gone from `write_config_ernie` (and out of its
   kept-args list, so an older ERNIE config's copy is not carried in); docs/ERNIE55.md:40's
   "--threads off here" now matches what the config writes. `--prefill-chunk 2048` *stays*:
   the review read upstream's stale comment - `layer_chunk_ernie` is implemented (:20172) and
   dispatched (:20206) with chunks on by default, so the chunked path and its docs (:42-50,
   :77-79) are the real thing; the comment itself was corrected ("on unless `DS4_ERNIE_CHUNKS=0`
   asks for windows") in the same commit.
8. **Fixed as far as this fence goes** - `a89d51493`. One story, picked as DeepSeek's own row
   already tells it: `docs/MODELS.md`'s ERNIE rows now say the engine compiles for HIP (gfx1201
   checked) while the ERNIE path itself has not run on an AMD GPU, next to the measured side
   card - so the setup's words (the same "NVIDIA from V100, and AMD" the DeepSeek entries use)
   are no longer contradicted by the table. The UI wording stays: the plan's card run is on
   mortar's RX 9070 XT, and pulling AMD out of the offer could refuse the manager's own PC.
   The HIP syntax check the review made the condition for keeping AMD ran (finding 5).

## MEDIUM

9. **Fixed** - `6d2e5288a`. `SAGUARO_DS4_SLOT_KEEP` is the name (read at `ds4_main.cpp:883`),
   and the row says "on by default" as SETTINGS.md's table does.
10. **Re-run, not fixable here** - the four plan-named modules again after every commit:
    `serve.test_ernie55` 8 OK, `serve.test_server` 213 OK, `ds4_iq_host_test` ALL OK,
    `ds4_cpu_prepare_stub_test` OK (one at a time, binaries current with the tree). Writing C++
    ERNIE tests or GPU-free SiTU-branch coverage is card-run territory (the kernels need a
    device), and the setup half has no test to extend - said plainly in REPORT §5 rather than
    papered over with a test that proves nothing offline.
11. **Closed by 1** - `f46e07a8c` committed the fix that sat uncommitted; `git status` is clean.

## LOW / INFO

12. **Recorded, behaviour untouched** - `9d76aeef5`. The `token_only_end` comment now names
    ds4-ERNIE as the known exception (its end *is* a vocabulary token, but `ErnieRewriter`'s text
    is what closes, so a quoted tag does end the reasoning). Adding `"ds4"` to the tuple would
    switch the model onto the token-only close with no GPU run behind it - a behaviour change
    the review itself marked "works as merged".
13. **Done** - one line in REPORT §2 (with 15 and 16), since it touches V4.1's state bytes.
14. **Not changed.** `ds4_gguf.cu:1662`'s unaligned-FP8-slice hazard is upstream's and latent:
    nothing in this fork cuts FP8 matrix views at non-128 offsets (the ernie loaders take whole
    tensors, `mla_kvb` reads the tensor itself). A defensive check would guard a path no caller
    builds; left for a real caller.
15./16. **Not changed, recorded** - OFF-path-visible INFOs, now noted in REPORT §2 (the `mat_f8`
    route only takes previously-refused packs; the slot's MLA section is self-consistent and
    `mla_layer_ids` is absent from every existing pack).
17./18./22. **Nothing to do** - the review's own clean findings (RX card locks/threads/stdout;
    eos default identical for every non-ernie pack; no secrets, no outside paths).
19. **Held** - extractor re-run this round: `serve/qfn_engine.py` byte-identical; the only
    `serve/server.py` touch was the finding-12 comment, and this hunk is not part of the
    generated file (`engines/qfn/serve/server.py` does not carry it).
20. **Fixed** - `58b0e084c`. The REPORT anchors the merge moved were refreshed against the
    *fixed* tree, grep-verified: frontend.py :282→:299, the slot trio→:11852/:11862/:11988
    (+:12257 `slot_identity`), the third server hunk→:6688-6709, the elastic sites→
    :1837-1851/:5035-5038/:5376-5386/:10734-11118.
21. **Half fixed** - `9a2f20199` fixed `docs/ERNIE55.md:5` (#1232→#1360); the review's other
    half does not exist: `grep 1232 CHANGELOG.md` is empty - the changelog entry was written
    "#1360" from the start.

## Off the review's list, found while fixing

- `keep_args` had `--threads` in ERNIE's kept list and `--tp` kept while GPUs were unchanged:
  both removed for this model only (deepseek's write_config untouched, `saguaro.py:7007`),
  so a re-setup cannot resurrect the two args finding 6/7 removed (`ed606680a`).
