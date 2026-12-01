# REVIEW-RESULT - IK3 audit (git diff 3d430a95b..ed98c5bc0) vs PLAN/REPORT-ik3-ik2-tp-pipeline-audit.md

**MERGE-WITH-NITS**

The diff is one commit, one file: `REPORT-ik3-ik2-tp-pipeline-audit.md` (added, 259 lines) - the plan's
deliverable was a design ("Design (no code)"), and none was written: no engine, test, doc, or generated file is
touched (`git diff --name-status` = `A REPORT-...md` alone; `serve/qfn_engine.py` present and unchanged). With no
code changed there is no feature-OFF path to compare, no lock or thread or stdout writer moved, and the
generator's source (`engines/qfn/serve/server.py`) untouched; the report cites only repo paths and `scratch/`
(gitignored: .gitignore:21), no secrets. The plan names no test module, so none was run, and nothing GPU was run
or built; the report's own GPU work is listed for the manager below. Every cited line was opened and read:
all ~50 `ik2_main.cu` / `mm3_link.cuh` / docs / `generate.cpp` / `server.py` citations checked out verbatim
(see Verified), and the report's own scratch dump of upstream `02610a5ec:src/ik2/ik2_main.cu` is byte-identical
to the git blob (re-extracted to `scratch/review-upstream-u85.cu`, `diff -q` equal; no conflict markers,
15504 lines). The findings are report corrections for a follow-up doc commit; none changes a build decision.

## Findings

### M1. Medium - "the elastic K/V spills to RAM" is not what happens under `--tp` (REPORT:57, :148, :149)
The report's baseline wall - "~360K to the spill", "512K: ... elastic K/V spills to RAM (ik2_vmm.hpp)",
"spills on the pass cut's stage A" - does not exist for the configuration it describes:
- the elastic K/V start is **explicitly not taken with `--tp` or two GPUs** (`src/ik2/ik2_plan.hpp:38-43`, the
  `!two && !q4 && !parallel && !tp` term; called with `g_tpn > 1` at `src/ik2/ik2_main.cu:8703-8705`), and
  `--tp` forces the resident path (`:8203`) and disables KV streaming outright
  (`:8204-8206`: q4 refused, `g_kv_stream = 0`);
- so today `--tp 2` commits the whole configured cache at load, and the load refuses a context whose cache does
  not fit (`:8759-8761` "a smaller --max-context"); a request that still runs out answers
  `@END error out_of_memory` and the engine continues (`:11810-11819`), per docs/INKLING2-MINI.md:174-175;
- even where the elastic path *does* run, its growth "is step 2 (VMM-backed K / V taking VRAM back from the
  coldest experts)" - experts demote to pinned host RAM, the K/V stays in VRAM (`ik2_plan.hpp:35-37, 123-127`) -
  until it lands "the engine announces the committed context as the conversation's ceiling". There is no K/V
  spill-to-RAM mechanism anywhere; the plan's premise (PLAN:8) was echoed, not audited, though the same audit
  caught the missing TOPOLOGY.md.
The fits/does-not-fit arithmetic of section 3 is unaffected (8 GiB/card > free VRAM either way), but the cells
should read "refused at load / request OOMs", not "spills", and section 0's "~360K to the spill" is a wall that
today is the configured ceiling (128K), not a soft spill point.

### L1. Low - wrong-file citations (2 places, 3 occurrences)
- REPORT:142 cites "experts 14.7 GiB + dense 1.1 GiB (INKLING2-MINI.md:249)". That fact is at
  **docs/INKLING2.md:249**; docs/INKLING2-MINI.md is 177 lines long, so the citation cannot resolve.
- REPORT:206 and :232 cite "docs/INKLING2.md:56" for the `tools/ik2/kl.py` / SQ-20 harness. docs/INKLING2.md:56
  is the drafter-and-vision-tower bullet; kl.py and SQ-20 are at **docs/INKLING2-MINI.md:55** (kl.py exists at
  tools/ik2/kl.py; the file does not appear in INKLING2.md at all).

### L2. Low - P1's `--stage` flag name collides with an existing global (REPORT:166-170)
`ik2_main.cu` already has `g_stage` - the weight-load staging buffer (src/ik2/ik2_main.cu:519), already consulted
inside `tp_init` itself (`:6313` `if (g_stage) die("--tp: the load's staging is still held")`). A pipeline-stage
global must be named differently (e.g. `g_stages`/`g_stage_n`); P1 should say so or the first build will fight it.

### L3. Low - m1's "escape hatch" is inert on the very path P0 probes (REPORT:163-165, :216-217)
The 20 s hang / refuse messages naming `SAGUARO_IK2_HOST_STAGE=1` do exist (src/mm3/mm3_link.cuh:164-168,
ik2_main.cu:8432-8433), and the flag is honored for the two-GPU split (ik2_main.cu:4360-4365) - but the `--tp`
peer-test `Links::setup` the P0 probe reuses hard-codes `force_host = false`
(ik2_main.cu:8426, arg after `sts`). On a cross-socket pair that hangs a test copy, setting the advertised flag
does nothing on that call; P0 must wire the env into `force_host`, or the message misdirects the operator.
(SETTINGS.md documents `SAGUARO_MM3_HOST_STAGE`/`SAGUARO_LINK_PICK` at docs/SETTINGS.md:2022-2023, not
`SAGUARO_IK2_HOST_STAGE` - that one is documented at docs/INKLING2.md:450; the P5 row is still owed.)

### L4. Low - section 3's VRAM-room column is internally shaky (all self-marked (est.), REPORT:145-149)
Same table row says "~9 room on layer-12" (512K cell) and "~10.2 GiB room" (1M cell); stage B of the layer-12
cut (experts 4.2 GiB/card) leaves ~8-9 GiB by the report's own arithmetic, so the "1M FP16 fits (layer-12)"
cell at 8 GiB/card has under ~1-2 GiB slack for CUDA context and work buffers - it should be marked borderline
like its neighbors. The room math also charges the 1 GiB `SAGUARO_IK2_ROOM_MB` to *every* card, while the cited
measurement leaves it on the first card only (docs/INKLING2-MINI.md:176-177) - conservative, worth one clause.
m4 ("restate from measured free bytes") already owns this; the cells just shouldn't read as two different room
figures for one cut.

## Verified (representative, all at HEAD; code is identical to the 3d430a95b base - the diff adds no code)
- Scope: diff = report file only; tree clean; `02610a5ec` on `saguaro/q1-u85-merge` only, and `efd95c42f`
  (the u85 merge tip) is not an ancestor of HEAD (`git merge-base --is-ancestor` exit 1) - REPORT:39-40, :243.
- `docs/TOPOLOGY.md`: absent from every branch (`git log --all -- docs/TOPOLOGY.md` and `git ls-files`
  both empty) - REPORT:9-12 finding confirmed.
- ik2_main.cu: :22-23 (`--dump` seams, names `tools/ik2_compare.py`, which is indeed absent from tools/);
  :32 (mm3_link include); :270 `Layer::dev` "layers in equal runs"; :317-331/:323 `Visit`/`Visit.mem`;
  :344-347/:348-355 `g_tpm` + `bind_visit`; :400-410 EP/old-TP; :1849 final tap 3 looped; :3556-3587 TwoGpu
  split comment; :3561-3563 the order/answers argument; :3591-3636 `two_send`/`two_take`; :3638-3641 Pf1
  "no peer access between these cards"; :6262-6361 --tp (parity :6266-6269, in-graph peer reads :6284-6298,
  `g_tpgraph[4]` :6308, `tp_init` :6310-6336, free-GiB line :6332-6333, `tp_push`/`tp_reduce` :6338-6359);
  :6372/:6618-6655/:6657 `tp_token_launches`/`tp_token`/`tp_forward`; :6887-6904 the hop (sync +
  `cudaMemcpyPeer` :6891-6896, #1107 bank quote :6897-6900); :6905/:6960 `g_pf`; :6910-6922 bank + `lp_pre`;
  :6924-6930 per-visit `msg`; :6932-6937 taps 5/23/41; :7958-8002 `check_preview` (:7978-7979 3+-GPU refuse,
  :7992 quote); :8190-8210 parse/refuse incl. :8205 `--parallel`; :8292-8303 `loop.core_start/_end` and the
  `n_visit - (n_pass-1) * n_core` line (:8299); :8413-8436 the all-peer die with the verbatim :8432-8433
  refusal; :8759-8761 resident fit; :8981 `Ly.dev = ... l * n_gpu / c.n_layer`; :11093-11115 INFO/VRAM lines.
- mm3_link.cuh whole: #1100 99.6 % (:3-4), setup :86-241, "a hand-off is a wait, not bandwidth" (:244),
  20 s message (:164-168), `pick_by_time` :250-353 with the exact "measured: %.0f us a round trip against
  %.0f us by the driver" (:349), two-half piece streaming `copy` :358-389.
- docs: BENCHMARKS.md:21 (4xT4 PCIe 3.0 x16 / 2x E5-2660 v2 / 251 GB, 45.4, 649/953) and :26 (Mini tp-2
  72.3 72.1-72.5, 976/1456, 128K); SPEEDS.md:9; INKLING2-MINI.md:105 (split 51.3), :115-116 (drifts by about a
  tenth), :176 (125K/131K, 1 GiB `SAGUARO_IK2_ROOM_MB`); INKLING2.md:229-232 (48 visits, 6..17 x3, windows at
  5/11/17/23), :243-244 + :562 (NVFP4 10.68 GiB layers 0-19 / Q8_0 4.03 GiB layers 20-23), :245-247 (KL
  6e-3..7e-3), :271-272 (bank fixed within a pass), :297 (32 KB/token FP16, 16 FP8), :310-312 (KV streaming =
  16 GB card at 1M); DIVERGENCE.md:442-447 (group `inkling-pairs`, 138 tok/s together, host sync every visit)
  and :459-463 (dropped 4-card drafter split).
- QFN precedent: generate.cpp:10520-10574 stage pipeline; :10542-10545 mapped-host hand-off default with
  `SAGUARO_P2P_HANDOFF=1` opt-in; server.py:1954 `--prefill-pipe` plumbing.
- upstream u85 blob: `--gpus N` split extension quoted at :3624-3627, `kMaxPeers = 7` at :3681, the order note
  at :5293, `SAGUARO_IK2_PART` row-splitting :3698-3710 - all as cited; it extends the split (GPU 0 keeps every
  prompt and the whole cache, :3616-3617), so "zero context gain" holds.
- arithmetic spot-checked: 48 = 24 + 12x2; loop-inside-one-stage splits 42/6 visits and 7/1 growing visits; the
  pass-boundary cut 24/24 and 4/4; 32 KB = 8 growing visits x 2 x 8 KV heads x 128 x 2 B; per-card growth
  16 -> 8 KB on a crossing cut, 14 KB on the layer-6/18 cut; 13.8 ms a token at 72.6; 288 us a visit; 1.41 s a
  2048-chunk at 1453; hop bytes (1+5) x 2304 x 4 = 55 KB decode, 113 MB a chunk; 14.71/2 = 7.4, core 6.41/2 =
  3.2, layer-12 B (4.27+4.03)/2 = 4.2 GiB - all consistent with the docs' constants.

## Tests
The plan names no test module and the diff changes no code, so nothing was run (CPU or GPU) and nothing in this
diff needs a test. Left for the manager, gated on the design actually being built (report section 5): m1 the
gpulink probe over the cross edges (`pick_by_time` us at ~55 KB and ~115 MB), m2 decode hop cost in situ,
m3 per-stage ms/visit, m4 real per-card rooms at 128K/512K/1M FP16/FP8, m5 read pipelining (P4 vs P4b),
m6 `--dump` per-visit diff vs `--tp 2` plus tools/ik2/kl.py against SQ-20. All are card measurements on
mangonel, not CPU test modules.

## Checklist (per REVIEW-BRIEF)
- correctness bugs: none in code (none changed); one substantive report error (M1) + citation errors (L1).
- feature OFF byte-identical: N/A - no code path touched; default behavior cannot differ from 3d430a95b.
- locks/threads/stdout interleaving: none added or moved (no code in diff).
- serve/qfn_engine.py: untouched; its source server.py untouched; no regeneration needed.
- tests exercising the change: N/A (design doc); plan names none - none run.
- paths outside the repo: none (report cites repo files + gitignored scratch/; coder's dump verified genuine).
- secrets: none in the diff.
