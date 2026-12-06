# REVIEW-RESULT - u2c-setup-parity-rebase

Verdict: MERGE-WITH-NITS - no blocking finding. The rebase is faithful (the three cherry-picks verified against
the originals in the object store, byte-identical except the two named conflict resolutions, which keep BOTH as
the plan directs); every plan module this review re-ran is green on the rebased tree with the report's exact
counts; the plan's one red bar item (tools.test_settings_doc) is verified pre-existing on dev itself and was
disclosed; feature-OFF paths are byte-identical; no locks/threads/stdout added; no generated file touched; no
outside-repo paths or secrets in code; no attribution lines. Four NITs below, none blocking.

Scope: `git diff 787351163050e2b97debb6a37bf8f2f1d34aaecd..HEAD` - 4 commits (10fc70ebf = u2b step 1,
6e4f508c9 = step 2, 823bc3522 = step 3, 7615c3b9e = the report), 10 files +375/-57. The code nine are +234/-57
exactly as REPORT:31 says (234 + the report's 141 lines = 375).

## Findings (by severity - all NIT; no MEDIUM or above)

NIT 1 - stale line citation in the report. REPORT:108 cites "docs/BENCHMARKS.md:23" for the Maya-L 1M
measurement; at HEAD the line is docs/BENCHMARKS.md:29 ("GLM-5.3-Flash Maya-L IQ3_S, 1M context, MTP | 17.3
tokens/s (16.4-17.8) | 145 / 364 tokens/s"). It was :23 at u2b's base (b2b2f7157) - dev-side edits to
BENCHMARKS.md moved it down afterwards; the rebase touches that file nowhere, so the citation was not refreshed.
The values cited are unchanged. Similarly minor: the cherry-picked step 2 message's "recommended_context
(saguaro.py:2392)" points at the docstring's first line (the def is saguaro.py:2391) - inherited from u2b's
message, kept per the cherry-pick convention, not worth a rewrite.

NIT 2 - the metal attribution conflates the recommendation with the menu cap (REPORT:20 and
serve/test_think_budget.py:116: "the Mac keeps its measured 131072 via/at recommended_context's metal branch").
recommended_context's metal branch (saguaro.py:2395-2396) returns DEFAULT_CONTEXT (32768): it keeps the Mac at
the usual recommendation and keeps Maya-L's 1M from reaching it; the 131072 is the Mac menu's own cap
(GLM_METAL_CONTEXTS, saguaro.py:147, offered at saguaro.py:7357-7358), which is unchanged. The behaviour claim
(the Mac is unaffected) is correct and the test's assertion (DEFAULT_CONTEXT) matches the code; the MODELS
comment at saguaro.py:283-284 ("the Mac's menu keeps its measured 131072") is worded correctly - only the two
citations above read as if the metal branch answered 131072. Related, disclosed at REPORT:94-97: the three
GlmMayaLContext tests (serve/test_think_budget.py:112-137) are not among the plan's named modules, so neither
the coder nor this review ran them; all three were verified statically against the code and pass by inspection -
Maya-L's entry carries no min_ram_gb/min_vram_gb, so the fits check at saguaro.py:2399 is ungated and 1048576
is in CONTEXTS (saguaro.py:146, checked at :2402); the four other quants the test names carry no "context" key
(only Maya-XS-IQ1_S at saguaro.py:217 and the new Maya-L at :280 do); metal returns at :2396 before any MODELS
read. The module is CPU-only (it patches mem_gb, no engine) - the manager may run it on any box.

NIT 3 - tools/qfn_fit.py:66: the comment "(both must stay among the contexts saguaro.py offers - QFN_CONTEXTS;
test_setup_qfn guards it)" now sits directly under SPLIT_PARALLEL (tools/qfn_fit.py:63), which is not a
context; "both" was already ambiguous at the base (it meant the split's context constants - the guard at
tools/test_setup_qfn.py:1155-1158 pins DEFAULT_CONTEXT / SPLIT_CONTEXT / SCALED_CONTEXT), and step 1's
insertion of SPLIT_PARALLEL above the line makes it read as if SPLIT_PARALLEL must be a context. Inherited from
u2b step 1 (the cherry-pick is faithful). Adjacent observation: the guard does not cover CONTEXT_MAX
(tools/qfn_fit.py:73), the value split_recommended_context can now return - it is in QFN_CONTEXTS
(saguaro.py:776), and choose_context's contexts.index(default) (saguaro.py:2387) would ValueError if it ever
moved out, so adding it to the guard's tuple would make the comment true of every context the plan can answer.

NIT 4 - tools/qfn_fit.py:249: split_recommended_context(ram_gb, quant, tier) never reads `quant` - the pinned
K/V is int8 KV_BYTES a context token whatever the quant (tools/qfn_fit.py:24) and the quant's expert size enters
through `tier`. Harmless (SplitContext1M loops the three quants to the same expectation,
tools/test_qfn_fit.py:551-566); a signature-symmetry nit only.

## Verified against the brief's checklist

1. Cherry-pick fidelity - the originals are in the object store (saguaro/q1-u2b-setup-parity-gaps =
   b2b2f7157 + 8cdaa086d + 4bd32e7e4 + a1a4f2def + 2f33c8896). Steps 2 and 3: the changed lines are
   byte-identical to the originals (only the auto-merge context differs - REPORT:28-30's spot-check confirmed:
   the Maya-L entry saguaro.py:273-302, recommended_context saguaro.py:2391-2402 and ik2_config_path
   saguaro.py:12197-12216 all read whole). Step 1: differs from 8cdaa086d only in the two machine_free lambdas
   of tools/test_setup_qfn.py - exactly the "keep BOTH" the plan named: dev's --prefill-pipe exclusion kept
   (the lists read ("--vram-reserve-mib", "--prefill-pipe") at tools/test_setup_qfn.py:1703-1705 and :1975-1976)
   and u2b's --max-context comparison kept (the "1048576" assertions at tools/test_setup_qfn.py:1712 and :1978
   present; the class docstrings say so). u2b's report commit 2f33c8896 (REPORT-u2b-setup-parity-gaps.md only)
   was skipped per the plan; the three code commits carry no REPORT/REVIEW/FIX/PLAN files.
2. Correctness, step 1 - split_recommended_context (tools/qfn_fit.py:249-259) uses qfn_context_cost's own
   boundary (saguaro.py:10270's `tier + kv_gib > ram - QF.RAM_SYSTEM_GIB`): 96 GB with the 76 GiB tier,
   76 + 24.75 > 88 -> 262144; 256 GB with no tier (the page cache holds the experts), 24.75 <= 248 -> 1048576;
   RAM unread (0), negative slack -> 262144. SPLIT_PARALLEL 2 is set_up_qfn's split default
   (saguaro.py:10395-10396) and the cost line re-prices at the chosen par (saguaro.py:10403) - the "the cost
   line says the rest once the answers-at-once is chosen" design (tools/qfn_fit.py:252-254) holds. plan()'s
   budget hoist (tools/qfn_fit.py:526-531) is a pure reorder (the budget reads only ram_gb/quant); the slow-clamp
   at :534-536 runs after the recommendation and pre-clamp can never recommend 1M where post-clamp would not, so
   the only divergence is the turned_off wording on a contrived slow+clamped PC. ctx_label (tools/qfn_fit.py:234)
   is character-identical to saguaro.py's context_label (saguaro.py:2372-2374) and to the old `ctx // 1024` + "K"
   for every context below 1M - the only wording change is at the reach ("1024K" -> "1M").
3. Correctness, step 2 - MODELS["Maya-L"]'s new "context" (saguaro.py:280) is ungated as claimed (no
   min_ram_gb/min_vram_gb on the entry; the only other "context" in MODELS is Maya-XS-IQ1_S's, saguaro.py:217);
   recommended_context reads it only for a "download" choice, metal returns first, and 1048576 is in CONTEXTS.
4. Correctness, step 3 - ik2_config_path (saguaro.py:12197-12216): cards None -> the base name, the old code
   path verbatim (the Strata call at tools/test_setup_ik2.py:987 is the caller that keeps it); the suffix is the
   sorted indices joined (-gpu01 / -gpu23, and -gpu<idx> after the -<rest> for a file of your own); the
   suffixed file's own where one is there; else a base-named config adopted in place when its "gpu" list equals
   the cards exactly (read_json's {} on missing or unreadable, saguaro.py:920-924, makes the adoption test
   safe); else the suffixed path to write. CN.locate (tools/config_names.py:69-77) normalises the maya-/saguaro-
   families both ways and GLOBS (tools/config_names.py:29) list the suffixed names as ordinary family configs -
   the listing/rename machinery is untouched, as the report says. write_config_ik2 hands it pc's indices
   (saguaro.py:12281) and writes "gpu" in the same order (saguaro.py:12303), so the adoption check and the
   same-configs check (saguaro.py:12288) agree. set_up_ik2_metal keeps its own -metal locate
   (saguaro.py:12560) - the Mac's config never takes a suffix. The only production caller of ik2_config_path is
   write_config_ik2 (repo-wide grep).
5. Feature-OFF / unchanged paths - one card keeps 65536 (tools/qfn_fit.py:531); RAM unread, tier-beside-K/V and
   every non-fitting split keep 262144; slow keeps 32768; the plan's lines for every context below 1M are
   byte-identical (item 2); Maya-L's metal and the other quants' recommendations are unchanged; ik2 cards=None
   and the -metal config are unchanged; no prefill-pipe identifier changed anywhere - the code diff contains
   none, RESIDENT_PREFILL_PIPE stands at saguaro.py:10746, and dev's pipe_arg/pipe_seed coexist with u2b's hoist
   in the same plan() args line (tools/qfn_fit.py:526-544), the auto-merge REPORT:40-42 claims, read whole.
6. Locks / threads / stdout - the diff adds no lock, no thread, no print (grep over both diff logs clean); the
   new functions are pure; write_config_ik2's step()/ok() lines are the pre-existing ones.
7. Generated files - serve/qfn_engine.py, engines/ and engines/qfn/serve/server.py are absent from the diff
   (git diff --name-only): nothing generated changed, no re-extract owed, nothing hand-edited.
8. No paths outside the repo, no secrets - the diff's only absolute path is REPORT:120's
   `/opt/llm/saguaro/configs/*`, prose declaring it outside the worktree (the manager's open question Q2); the
   code paths are all ROOT-relative; the tests' api_key "k" is a placeholder fixture.
9. Hygiene - no attribution lines (trailers empty on all four commits; message scan clean); each commit stages
   only its own files (step 1: 3, step 2: 3, step 3: 4, report: 1); scratch/ is gitignored (.gitignore:22) and
   holds the coder's bar-*/base-*/mine-ling-* logs; the scratch/basewt worktree is gone, as REPORT:140-141 says.

## Tests re-run here (the plan's modules, one at a time, TMPDIR=scratch/tmp, no GPU)

- tools.test_qfn_fit 54 OK (REPORT:73's "u2b's 53 + dev's PipeArg") - SplitContext1M, the live-split and
  policy-matrix rows at 1048576, the slow-zone "a 32K context instead of 1M".
- tools.test_setup_qfn 187 OK + 1 skip (the pre-existing ref/live-ud-q4.json check; ref/ is not in the repo) -
  LiveT4Parity's --max-context == "1048576" beside dev's pipe assertion, Layouts1To4T4's 65536 / 1048576 /
  262144 rows (the slow 32/64 GB rows assert 32768 in their own test, tools/test_setup_qfn.py:1891-1907), the
  pinned 4x T4 config.
- tools.test_setup_ik2 70 OK - the per-pair names, the adoption, the Strata cards=None call.
- tools.test_setup_qwen4 95 OK, test_setup_all_gpus 4, test_setup_memlock 9, test_setup_download 5,
  test_setup_amd 37, test_setup_tui 25 - all OK at the report's counts; the Qwen4 and the step-2-adjacent
  setup paths run green on the rebased tree.
- tools.test_settings_doc 5, 1 failure - SAGUARO_UPDATE_REEXEC (read at saguaro.py:3634) has no
  docs/SETTINGS.md row: verified pre-existing dev-side - the read arrived with 0910c2318, an ancestor of the
  dev base 787351163, and the diff touches neither the read nor SETTINGS.md; the failure reproduces identically
  here (the coder's base A/B log is scratch/base-test_settings_doc.log). The plan's bar says green; this is the
  one bar item red, for a reason outside the rebase - left to the manager as REPORT §5 Q1 says (one SETTINGS.md
  row greens it, as its own dev commit).

Not re-run here: the remaining tools/test_setup_*.py (buildlog, data_folder, dash, ds4, hy4, intel, ling, mm3,
server_settings, vswhere - the coder's green runs and the dash/ling A/B-against-base are logged under scratch/;
the diff touches no dash/TUI/ling/sha256 path, the nine-file list, so those documented flakes cannot come from
the rebase), and serve.test_think_budget / tools.test_maya_models (not the plan's modules - REPORT:94-97; the
former's three new tests verified statically, NIT 2).

## GPU tests owed to the manager (none run here - no CUDA/HIP binary, no engine, no nvidia-smi)

The report §4's list stands, carried from u2b §7 plus the one interaction the rebase creates: the fresh QFN
UD-Q4 config's start on the T4 box - now writing --max-context 1048576 together with --prefill-pipe auto:<rate> -
is the run that confirms the engine measures the pipe at 1M and the YaRN 4x path holds there; GLM Maya-L at 1M
(a fresh saguaro-l.json start; with SAGUARO_GLM_ELASTIC unset, the 0 MiB-pinned-at-load INFO line); Inkling
-gpu01 and -gpu23 (both starts on the one box); the adoption path on a machine whose setup wrote the base-named
Inkling config; the ledger migration rehearsal (unchanged by u2b/u2c). No GPU work of any kind was run in this
review.