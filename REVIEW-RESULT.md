# REVIEW-RESULT - A2 parity refresh (read-only audit), diff bbf26a1ed..27adbd112

MERGE-WITH-NITS

## Scope and shape (all clean)

The whole diff is the report itself: `git diff --name-only bbf26a1ed..HEAD` =
REPORT-a2-parity-refresh.md only (+163). No code changed, serve/qfn_engine.py untouched, no
build files, no test module, nothing built, no GPU - the plan ("No code changes, no GPU", "the
plan names none") is honoured exactly, so the OFF-path / locks / threads / stdout-interleaving
checks are vacuous for this diff. No secrets; every path cited is inside the repo. The commit
(-f past the shared exclude, the house way for *REPORT-*.md) has no forbidden trailers.

The report's method claims hold: 1286 commits a065bb515..bbf26a1ed (re-counted); the merge list
hashes all exist and say what the rows use them for (363ffd72d fatal trace, b7c1cd03b GLM elastic
default, f02617f2d g9+elastic chain, 2b1a62977 G10, f5e351cf9 a2 review, 390fc2eee HIP granule
arena, 549edd0ea/bfc923d58 Hy4 1M + pooled keys, 9bb29554a AMD elastic off, d0969995a #1342,
4862eea97 pooled indexer keys); the pending branches exist exactly as named (q1-l0..l3, q1-g15,
q1-e1/e2 with merge-base into dev = fba6d7e02); Ling's intake claim checks (PR #1224 commits on
dev; the v1.1.79-88 range rides u84c/u88 merges).

## Citation audit (the report's whole product is cites - I re-opened them)

A scripted pass (scratch/cites.py, kept in gitignored scratch/) checked 159 file:line cites for
the expected token at the cited line: 151 exact. All 8 non-hits were then read by hand; five
were my regex being narrow (park "usage :1029" is generate.cpp:1029's help line 16384/RAM/8;
generate.cpp:1033-1036 is the --session-dir help; SETTINGS.md:117 carries SAGUARO_GLM_SLOT_DIR
`<pack>/slots`; moe_fused_rdna4.cu:1 is the HIP-only header; hy4_model.cu:4999 clamps to the
pack's g.context). Three became nits below. Spot-verified verbatim and true: the READY strings
(GLM generate.cpp:5039-5040, DS4 ds4_main.cpp:798-800 keep_word, MM3 mm3_main.cpp:813/1275, Hy4
hy4_main.cpp:996 "stop pause keepread", IK2 ik2_main.cu:13971-13973 with the keepread gate
keep_n>0 && draft_snap_on, QFN generate.cpp:13661 no pause word); server.py:1689-1701 words-are
truth + :1703-1704 mm3 fallback + :1745-1752 ik2 fallback + :1753-1754 hy4 fallback + :1691
maya-metal exclusion; hy4_model.cu:2063-2066 says the sweep's 6144-refusal verbatim; glm_model.cu
:3875-3880 default-since-1.2.5 + HIP static; mm3_model.cu:2262-2266 coldest-experts rule; ik2
:11204-11210 fallback with g_kv_run lowered at :11209; park_policy.hpp:154-161 default_free_floor
= min(16 GiB, total/8); session_dir.cpp:697-710 the RAM-refused restore keeps the entry idle and
the file; models.py:55-68 (CONTEXT_TESTED ds4/qfn 1048576, hy4/ik2 131072, mm3 262144); saguaro.py
menu lines 136-139/622/654-655/661-663/728/8509/8791-8798 (G13 guard + why + gate), 8979
HY4_AMD_RECOMMENDED, 1892-1896 the Pascal paragraph; CMakeLists.txt:66 hip_backend, :1083-1105
SAGUARO_IK2_PASCAL, :1965/1992 Pascal tier and STRATA_EXPERIMENTAL_SM60 gone (0 hits);
CHANGELOG.md:41 host-K/V race, :43-47 the sticky-fault entry, :168/:184-187 the elastic rows
(73 MiB at :187), :182 the 19.3/377 IQ2_S pair, :195, :448-455 known issue; every negative claim
(grep-empty maya-ling/src/ling in CMakeLists.txt, no ling offering in saguaro.py, zero "ernie"
anywhere in the tree, no YaRN/rope-scaling in src/ling, ling wmma body compiled out at
ling_kernels.cu:6 + guard, Ling ServeLines STOP/WRAP-only :615-619 and :1012 ERR unsupported);
ling READY :924 "stop pause"; test names the briefs lean on all exist (serve/test_priority.py,
tools/test_docs_new_engines.py, tools/test_setup_qfn.py's MacContextG13 at :2193,
tools/test_direct_read.py's src/ling cite at :175, tools/hip_syntax_check.py,
hy4_elastic_test/hy4_plan_test ctest targets CMakeLists.txt:264-279). The ERNIE brief's figures
(m_cache 1152 B + m_ik 256 B x 6 layers, 8.9 GB at 1M) check against the e2 branch's own code and
review body (m_ik is FP16 [ctx][128] = 256 B; 1408 x 6 x 1048576 = 8.86 GB).

## Nits (citation drift only - no finding changes a cell's conclusion or a brief)

1. LOW, serve/models.py line-off: the Hy4 row and brief 11 cite models.py:67 for "untested past
   131K so far" - that comment sits at models.py:63 (the HY4_CONTEXTS continuation, :60-63); :67
   is the QFN comment. The data claim itself stands (CONTEXT_TESTED hy4=131072 at :66).
2. LOW, wrong source for a figure pair: the Hy4 AMD cell attributes "19.3 write / 377 read" to
   "docs/MODELS.md AMD column" - MODELS.md's Hy4 row (:228) says 17.3/445 (Maya-S); the 19.3/377
   pair is the IQ2_S re-measure at CHANGELOG.md:182 (commit b7a040e6e). The CHANGELOG cite given
   beside it is correct; drop or qualify the MODELS.md half of the cite.
3. LOW, drifted cite in brief 7: ik2_main.cu:11496-11518 (keep-off rewind) are the g9-review's
   line numbers, not HEAD's - u84c moved the body; today it is :14880-14934. "per the g9 review"
   hedges it, but the header's "all cites above were opened at HEAD" says otherwise.
4. LOW, README table rows: the IK2 row cites README.md:40,42 twice - :42 is the Qwen3.8-Flash-Next
   row; Inkling 2 Mini is :43. (QFN's "README.md:40-41" cites the table header + rule, which
   works for a column claim but is the same looseness in the other direction.)
5. LOW, brief 6: the ~73 MiB sentence is CHANGELOG.md:187, not the cited :183-185 (the range does
   hold the AMD-elastic entry it belongs to).
6. INFO, brief 9 quotes REPORT-g13-metal-qfn-1m.md's body (exit-86 stubs etc.); that report is not
   in HEAD's tree - it rides branch saguaro/q1-g13-metal-qfn-1m (force-added at d68cbd211). The
   quoted facts do hold at HEAD independently (saguaro.py:8792-8798, docs/METAL.md:15-20); a
   branch pointer would make the cite self-contained.
7. INFO, "saguaro.py:1895 names GLM among the engines not measured on a Pascal card": the sentence
   names only IK2 and QFN as measured; GLM qualifies through "the engines not named here". True
   indirectly, not "named".
8. INFO, cosmetic: the closures list writes "merge b7c1cd03b.." with trailing dots; the unqualified
   "usage :1029" after park_policy.hpp (289 lines) reads as a park_policy cite but means
   generate.cpp:1029.

## Plan coverage

All plan asks are met: the A1 column set redone at today's dev with every cell re-cited and
changed cells marked; Ling audited live with its build/setup gap named (verified); ERNIE correctly
gets no row (grep-empty in the tree) and lands as brief 12; the known-since items (Hy4 AMD whole
K/V at load - commit 9bb29554a, hy4_model.cu:2063-2066; QFN floor min(16 GiB, RAM/8) -
park_policy.hpp:154-161) are reflected exactly; 12 briefs each carry what/where/a CPU-only proof
and the card check; the consolidated GPU list (7 rows) is the manager's, nothing was run.

No code to change, so nothing to fix before merge; the six LOWs are one-pass corrections for a
follow-up touch (or the next audit revision) - the audit stands as the 1.2.6 input. GPU: none
touched, none run; the report's card list stays with the manager.
