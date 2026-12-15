# REVIEW-RESULT.md - review of 482bf006e0..HEAD (kl-qwen4-set) against PLAN-kl-qwen4-set.md / REPORT-kl-qwen4-set.md

**Verdict: MERGE**

Reviewed `git diff 482bf006e05f4410fa4501245d7d1528f2b0156d..HEAD`: three commits, three files - tools/qfn/kl.py
(bdb5b633a8), tools/qfn/kl-set-qwen4.json (c9738fe440), REPORT-kl-qwen4-set.md (c5bf2fe926). The worktree is clean;
nothing else is touched. No GPU, no engine, no nvidia-smi: every check below is CPU-only. The plan's one named CPU test
(build twice -> identical file) was re-run by the reviewer and passes, and reproduces the committed set byte-for-byte.

## What was verified (with evidence)

1. **Scope / generated files.** The diff touches no engine, serve or generated code: serve/qfn_engine.py and its
   generator path are untouched (the diff's file list is the three above), so the "generated file only via source +
   generator" rule is satisfied trivially. tools/qfn/kl-set.json (the Qwen3.8 frozen set) is untouched - its keys are
   still prompts/short_read/topk, with no im_start/im_end.
2. **The plan's CPU test, re-run here.** `kl.py build --tokenizer scratch/qwen4-pack/tokenizer --out ...` twice:
   the two builds are byte-identical to each other AND to the committed tools/qfn/kl-set-qwen4.json
   (sha256 9006c31f...b9aa; logs scratch/review-build-1.log, scratch/review-build-2.log, outputs
   scratch/review-build-{1,2}.json, `cmp` clean). Per-prompt counts match the report exactly (prose-ops 21054/20023/1030,
   code-cpp 29054/28023/1030, agent-tools 13587/12558/1028, yaml-config 9485/8454/1030, code-py 15053/14022/1030,
   prose-notes 12053/11022/1030; 100286 ids, short_read 1038, im_start 248045 / im_end 248046 recorded).
   The build's own split check passed for all six prompts.
3. **Run path, re-run here (--dry-run, no engine).** Against scratch/cfg-test.json the output matches the report §3.3:
   --expert-profile-save dropped (DROP_VALUE), the FIXED args appended, --short-read 1038 from the set, and
   SAGUARO_LOGPOS_EXTRA=248046 / _TOPK=64 / _EXTRA sourced from the set, CUDA_VISIBLE_DEVICES=1, the config env merged.
   The env line's empty `HIP_VISIBLE_DEVICES=` is the pre-existing os.environ copy, not from this change.
4. **The report's factual claims spot-checked, all true.** All 15 prompt-source files exist in the tree (the 7 OPS_DOCS,
   4 YAML_DOCS, 4 NOTE_DOCS, plus serve/server.py); `SAGUARO_LOGPOS` grep counts are 7 in generate.cpp and 2 in
   verify.cpp as claimed; the engine's SAGUARO_LOGPOS_EXTRA default 248046 is at engines/qfn/src/program/generate.cpp:26397;
   the transcript ranges hold what the report says (the read_windows lambda at generate.cpp:26348, window_logprobs at
   verify.cpp:4180, the short-reads description at short_reads.hpp:1-66); kl.py's own 1-260 / 260-380 ranges exist
   (539-line file). The frozen set's leading ids match the Qwen3.8 set's over the shared ask prefix for all six prompts.
5. **Correctness of the code change.** The chat-boundary ids now come from the tokenizer's own table with a loud refusal
   when absent (tools/qfn/kl.py:161-164); from_dir (tools/strata_tokenizer.py:293) is the same reference the server uses,
   reads "pre" from tokenizer.json (qwen4 supported, tools/test_tokenizer_qwen4.py covers it) and the special ids;
   doc_prompt / agent_prompt / cuts take the ids as parameters with no behavioural change to the prompt shape;
   docs_text / grep read utf-8 explicitly (determinism across hosts); cmd_build's split check and short_read formula are
   unchanged apart from the parameterisation.
6. **Feature-OFF behaviour unchanged.** Nothing in the diff is on a runtime path: the engine, serve/ and the generated
   qfn_engine.py are untouched. For the OLD Qwen3.8 set (no im_end key) cmd_run sets no SAGUARO_LOGPOS_EXTRA
   (tools/qfn/kl.py:228), so the engine's own 248046 default applies exactly as before; compare/read paths are unchanged.
   (For Qwen4 the value 248046 equals the default anyway - the passthrough is right by construction for future packs.)
7. **Locks / threads / stdout.** The diff adds no locks and no threads; the queue-reader thread and the prints in cmd_run
   are untouched (flush=True where they were). No nested acquire of a non-reentrant lock is introduced anywhere.
8. **Tests that exercise the change.** The plan names one CPU test (build twice) - run, passes, and reproduces the
   committed artifact; the dry-run adds run-path coverage. No other test modules exist for this tool; the plan names none.
9. **No paths outside the repo, no secrets.** The only absolute default is the pre-existing $QFN_TOKENIZER /
   /opt/llm/models lead's-box default (tools/qfn/kl.py:22); every new source path is repo-relative. The report's
   Hugging Face URL is public (no token); the Mac-side pack path it mentions is a skip-note, not a dependency.

## Findings by severity

### HIGH / MEDIUM

None.

### LOW / nits (no action required to merge)

1. **The agent-tools prompt is self-referential** (tools/qfn/kl.py:126-146: the transcript reads kl.py's own lines
   1-260 and its scored tail is 260-380). Any future edit to kl.py makes the committed set stale against a rebuild -
   disclosed as REPORT §6.2; the frozen JSON is the pin, and the rebuild above proves the committed set matches this
   commit's kl.py exactly. A one-line warning printed by build when the agent source is kl.py itself would make the
   coupling self-evident at rebuild time.
2. **The recorded topk is ignored by run/compare.** The set now records "topk": 64 (tools/qfn/kl-set-qwen4.json), but
   cmd_run and read_run keep using the module constant TOPK (tools/qfn/kl.py:226, 332). Pre-existing shape, harmless
   while TOPK stays 64, but a future set with a different topk would be parsed with the wrong slice silently. Worth
   wiring st["topk"] through when someone next touches those lines.
3. **yaml-config's head shrank 12000 -> 8454** (the repo's four CI workflows are shorter than the old mangonel
   llama-swap yaml). Disclosed as REPORT §6.1; the shrink rule handled it and the split check passes (windowed 1030 >=
   TAIL 1024). Accepted as a deliberate consequence of in-repo sources.
4. **The Qwen3.8 set can no longer be rebuilt by this tool** (its mangonel sources are gone by design). Disclosed as
   REPORT §6.3; the frozen tools/qfn/kl-set.json stays as the Qwen3.8 gate's pin. Fine as documented.

## GPU tests owed to the manager (none run here - CPU-only review)

- The SAGUARO_SM61_EXPERT_GRP KL gate on Paul's P40 (gpu [1]), exactly as REPORT §4: the two kl.py run arms
  (SAGUARO_SM61_EXPERT_GRP=0/1) over the COMMITTED tools/qfn/kl-set-qwen4.json (do not rebuild on Paul) + compare, with
  the on-arm's sm61_expert_grp start-up-line check and the PASS rule printed by compare. The kernel itself lives on the
  unmerged branch saguaro/q1-port-sm61-expert-grp-v2 - the gate's on-arm needs that build.
- The port branch's own owed list stands beside it (sm_61 nvcc compile, HIP compile, sm61_expert_grp_parity both arms,
  full build, its REPORT §5 load matrix) - not duplicated here.

## Reviewer's own commands (for the record; outputs under scratch/)

- git diff/log over 482bf006e0..HEAD; sha256 + field dump of tools/qfn/kl-set-qwen4.json
- /opt/llm/saguaro/.venv/bin/python tools/qfn/kl.py build --tokenizer scratch/qwen4-pack/tokenizer --out
  scratch/review-build-{1,2}.json (twice; cmp vs each other and vs the committed set - identical)
- .../python tools/qfn/kl.py run --config scratch/cfg-test.json --set tools/qfn/kl-set-qwen4.json --out
  scratch/review-dry --dry-run (no engine spawned)
- Existence/grep/sed spot-checks of the 15 prompt sources, the SAGUARO_LOGPOS counts, generate.cpp:26397 and the
  transcript ranges; head-id comparison of the two frozen sets. No GPU binary, no engine, no card touched.