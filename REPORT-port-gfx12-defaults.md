# REPORT-port-gfx12-defaults - the RX 9070 XT (gfx1201) default stack from Strata #9169 + #9165 (+ #9194 check)

Base: `3e72339715` (Saguaro 1.3.6-rc5), branch `saguaro/q1-port-gfx12-defaults`. Plan:
`PLAN-port-gfx12-defaults.md`. Inputs: the plan's source report was not in this worktree
(`saguaro-q1-up-strata-1211`'s `REPORT-up-strata-1211.md` is off-limits under the run brief), so it was
regenerated inside the worktree from this repo's own git history: `git show
fb4fd6c113:REPORT-up-strata-1211.md > scratch/report-up-strata.md` (the up-strata-1211 branch's REPORT final
commit), and its section 2 #3 / section 3 batch 2 / section 4 / section 6 are what this port follows. The
`plans/q1/upstream-1211/diffs/` directory the plan names is in neither this tree nor its history (checked:
`git log --all -- plans/q1/upstream-1211/diffs` is empty), so the ports follow the report's descriptions, as
the 12-09/12-11 ports before them did. No GPU of any kind was run or built against: this host has no nvcc and
no hipcc (`which` finds neither), so the real CUDA and HIP syntax checks are the manager's (below).

## 1. What changed (four commits, named paths, no attribution lines)

### c4208636f0 - #9169: the gfx12 DFlash2 window cap and draft confidence (Strata PR 9169, MIT)

`engines/qfn/src/program/generate.cpp` (+18/-1), the dflash2 load block (~:7005): after the per-card-class
`dflash2_auto_cap(uma, cc_major)` call, a `#if defined(SAGUARO_USE_HIP)` block keys on
`gfx_arch_is_gfx12(dp.gcnArchName)` and, unless `SAGUARO_GFX12_DEFAULTS=0`, sets cap 4 (when `--draft-cap` did
not) and `draft_conf` 0.10 (when it was 0.0), printing one line when it prunes. Upstream's measurement, quoted
in the commit body: **+14.9 % to +64.8 % decode on Linux RDNA4, 100 % token-for-token bit-exact greedy**
(CyberZenSec; their engine runs Qwen4 DFlash2 - ours is Flash-Next's DFlash2, so the direction is measured on
the card family and our A/B is owed, section 4). Bit-exact because the cap/conf are window policy: the target's
verify window decides every committed token. Windows and every other arch are untouched (`uma`, `cc_major` and
the small-NVIDIA line keep their shapes).

This block is **byte-identical to `a7541159a6` on `saguaro/q1-port-df2-qwen4`** (the same port, done on that
task's branch; its patch applied to this base at offset -31 and was applied as-is, then committed under this
task's message). The two branches therefore carry the same hunk and merge clean; if the manager lands only one,
the other's merge is a no-op on this file.

### 699ad582e5 - #9165: the gfx12 defaults table takes the bit-exact batch stack + Q8_PACKED (Strata PR 9165, MIT)

`engines/qfn/src/core/arch_defaults.cpp` (+21/-2): the gfx1200/gfx1201 table grows from 5 rows to 10 -
`SAGUARO_Q8_PACKED`, `SAGUARO_CKPT_POOL`, `SAGUARO_SLOT_CKPT_MOVE`, `SAGUARO_SLOT_COPY_DIRECT`,
`SAGUARO_SLOT_COPY_BATCHSYNC`, all "1". Upstream's measurement, quoted in the commit body: the 9-switch exact
parallel batch stack + Q8_PACKED default on Linux RDNA4, **100 % token-for-token bit-exact, +15..65 % decode**
(CyberZenSec). Of their 9 switches, the five above are the ones this tree already carries (the survey report's
ALREADY-HAVE row for 9165 names exactly these; the mechanisms are pre-existing and each says the same bytes
move: generate.cpp:353-359 the pool's "every byte is overwritten by the copy, so the checkpoints are the
same", :389-401 the move's "the same bytes are restored from another container, so the tokens are the same",
:16189-16210 the copies' "the same bytes into the same places", :402-411 the batch sync's "the same copies in
the same order on one stream, so the slot holds the same bytes"; Q8_PACKED is the lossless load-time repack the
gfx1151 table carries, +2.3 % there, S26). Their `ROUTE_WIN` and `CKPT_POOL_READY` have no switch in this tree
and stay out (ROUTE_WIN is new work, not a default row - the survey's CHECK answer). The gfx1151 decode kernels
stay out per the table's own note (notes-142-amd.md measured them slower on the R9700); `SAGUARO_GFX12_DEFAULTS=0`
still turns the whole table off and a switch the user set is kept (apply_arch_defaults' rule, unchanged).

`engines/qfn/src/core/arch_defaults_test.cpp` (+20/-4): the gfx12 section now pins 10 rows and the five new
names, and the discrete-card apply check unsets the table's ten switches first. That check
(`apply_arch_defaults("gfx1201", false).empty()`) passed before **only incidentally**: the five prompt switches
are a gfx1151 subset, and the test's earlier gfx1151 apply had already put them in the environment, so the
gfx1201 apply had nothing left to set. With rows the gfx1151 table does not carry it would have failed; the
check is now state-independent and asserts the table's full 10.

### 2ef958ec60 + 73a1250c18 - the credit and the lines (docs)

`NOTICE.md` (+7): the two ports credited to Strata PRs 9169 / 9165 (CyberZenSec) under the existing Strata MIT
credit, with their measurement numbers named as theirs. `CHANGELOG.md` (+8): one user-word bullet under a new
`### Saguaro 1.3.6 (unreleased)` section above rc5's (the house shape from the 9342 and loop-guard ports), the
speed number quoted as upstream's. `docs/SETTINGS.md` (+6/-2): the AMD arch-defaults paragraph said RDNA 4 gets
the five prompt switches only - it now lists the five 9165 rows with their credit and the 9169 window
cap/conf default with its escape hatches. (The plan named only the CHANGELOG line and the NOTICE credit; the
SETTINGS.md paragraph would otherwise have been false the moment 699ad582e5 landed.)

## 2. #9194 CHECK - does our HIP DFlash2 GEMM select a variant per arch? (no code change)

Read, not run (the bench needs a card - section 4): **no.** `df2_gemm` (engines/qfn/src/kernels/cuda/dflash2.cu:732)
picks its variant by shape alone - `g_gemm_variant != 0 ? g_gemm_variant : (rows % 32 == 0 ? 1 : 2)` - with the
override bench-only (`df2_gemm_variant`, dflash2.hpp:51-52 "Bench only"); there is no per-arch table and no
`gcnArchName` read anywhere in dflash2.cu (grepped). `dflash2_gemm_bench.cpp` times variants 1-9 over six shapes
but this tree's copy prints only us / GB/s per variant - it does not checksum variants against each other (the
survey report's "the same bit-identity pattern" is their bench's property; ours would need the checksum added
before a variant table could be justified). So #9194's gfx1200 row (31 up to 3072, 42 above) has nothing to
attach to here, their gfx1201 pick is "unchanged" by their own report, and the CHECK's open half - is the
gfx1201 (9070 XT) pick measured, i.e. which variant is fastest per shape on the card - is a card run (section 4).
No port, no commit; if the bench ever earns a variant table, the bit-identity checksum comes first.

## 3. Tests run (CPU only, one at a time; nothing GPU)

1. `arch_defaults_test` (the module the 9165 rows live in): built
   `g++ -std=c++20 -Wall -Wextra -I engines/qfn/include engines/qfn/src/core/arch_defaults_test.cpp
   engines/qfn/src/core/arch_defaults.cpp -o scratch/build/arch_defaults_test_new` - rc 0, no warnings - and
   run: **OK, rc 0** (every check including the new 10-row gfx12 pins and the rewritten discrete-card apply).
2. `generate.cpp` host syntax (the 9169 block's file): `g++ -std=c++20 -fsyntax-only -DSTRATA_VERSION='"stub"'
   -I scratch/stubs -I engines/qfn/include -I engines/qfn/src` with scratch stub CUDA headers (scratch/stubs -
   this host has no CUDA toolkit) - **rc 0, 0 errors**. This is the non-HIP path; the new block is inside
   `#if defined(SAGUARO_USE_HIP)` and a real HIP preprocess needs hipcc (section 4).
3. The 9169 block's behaviour, compiled and run as a harness (`scratch/hip_block_check.cpp`, the block verbatim
   against the real `gfx_arch.hpp`): `GCN=gfx1201` -> cap 4, conf 0.10, `--spec 8` capped to 4 with the
   measured-width line; `GCN=gfx1201 SAGUARO_GFX12_DEFAULTS=0` and `GCN=gfx1151` -> unchanged (cap 0, conf 0.0,
   spec 8). All as intended.
4. `tools.test_repeatable_switches` (the CI gate that scans every `SAGUARO_*` read the tree starts; the 9169
   block adds a `getenv("SAGUARO_GFX12_DEFAULTS")` read in generate.cpp): `/opt/llm/saguaro/.venv/bin/python
   -m unittest tools.test_repeatable_switches` - **Ran 5 tests, OK** (the switch was already in the NEUTRAL
   list; no new switch name is introduced by either port).

Not run here, for want of the toolchain or a card (section 4 lists them for the manager): the nvcc and hipcc
syntax checks, the engine build, `ctest -R arch_defaults_test` / `-R draft_cap_test` in a real build dir
(draft_cap.hpp is untouched by this port - the cap lives in generate.cpp, matching the sibling branch - so
draft_cap_test's expectations do not move), and every on-card run.

## 4. The manager's GPU list (RX 9070 XT, gfx1201, HIP - the mortar A/B the plan asks for)

1. **Builds / syntax:** the gfx1201 HIP build (`CMAKE_HIP_ARCHITECTURES=gfx1201` per docs/AMD_RDNA4.md) and the
   CUDA build's syntax check on a ROCm / CUDA host - neither toolchain exists on this host.
2. **9169 cap/conf A/B (solo + 2 chats, greedy tokens equal):** Flash-Next DFlash2 on the 9070 XT, arm 0 =
   defaults (the new cap 4 + conf 0.10; the start prints the prune line and the "windows capped at 4" line),
   arm 1 = `SAGUARO_GFX12_DEFAULTS=0` (the only off switch - `--draft-cap 0` means "by card class", which is
   what the default now fills in). Greedy tokens must be equal between the arms (bit-exact class);
   their +14.9..64.8 % is Qwen4 on their engine - ours is the number owed.
3. **9165 stack A/B (solo + 2 chats, greedy tokens equal):** arm 0 = defaults (the ten-row table; the start
   prints "gfx12 (RDNA4): 10 exact speed switches"), arm 1 = `SAGUARO_GFX12_DEFAULTS=0`. Greedy tokens equal;
   decode tok/s both arms, solo and beside a second chat. The +15..65 % is their stack on their engine.
4. **9165 subset check (cheap, same boot):** if the full-stack arm regresses, the four batch switches are
   host-side memory motion and can be bisected against Q8_PACKED alone (`SAGUARO_Q8_PACKED=0` keeps the rest).
5. **9194 CHECK on the card:** run `dflash2_gemm_bench` on gfx1201 - which of variants 1-9 is fastest per shape
   at the drafter's row counts - and (if a variant table is ever wanted) add the checksum-against-variant-1
   comparison first; our bench prints timings only.
6. **The standing start proof:** ten clean starts on the 9070 XT box with the defaults on (the table's stderr
   line, no other change to the start's output).

## 5. What did NOT change, and why

- The gfx1151 table (18 rows) - untouched; its decode kernels stay out of gfx12 per notes-142-amd.md.
- `dflash2_auto_cap` / `draft_cap.hpp` / `draft_cap_test.cpp` - the gfx12 cap is a HIP-only block in generate.cpp
  (cc_major is 0 on HIP and the header's signature carries no arch name), byte-identical to the sibling branch's
  port, so the header and its CPU test do not move.
- `ROUTE_WIN`, `CKPT_POOL_READY` - no switch in this tree; new work, not a default row.
- `serve/qfn_engine.py` - untouched (and this tree has no engines/qfn/serve generator pair to regenerate it
  from; the file carries none of the touched switches - grepped).
- The bit-changing gfx12 prompt set (`SAGUARO_HIP_WMMA` / `SAGUARO_PF_FUSED`, gfx12_platform_defaults.hpp) -
  untouched; this port adds only exact rows.

## 6. Open questions

1. **The plan says "never commit REPORT/PLAN"; the operator's brief says to write this report and commit it.**
   The brief wins (the house way per 83413fc4c7 and the loop-guard report): this file is force-added past the
   shared `info/exclude` that names `REPORT-port-gfx12-defaults.md` and `PLAN-port-gfx12-defaults.md`; the PLAN
   stays uncommitted.
2. **`--draft-conf 0` does not survive the 9169 default.** The block tests `o.draft_conf == 0.0`, which cannot
   tell "unset" from the user's explicit `--draft-conf 0` ("0 disables" upstream), so an explicit 0 is pruned at
   0.10 anyway; `SAGUARO_GFX12_DEFAULTS=0` is the true off switch. Kept byte-identical to the sibling branch's
   committed port so the two merge clean - if the manager wants the explicit-0 escape, it is a one-line
   `draft_conf_set` flag in both branches, not here alone.
3. **Q8_PACKED on gfx12 vs notes-142's "decode half slower".** notes-142-amd.md (not in this tree) measured the
   gfx1151 decode half slower on the R9700 (gfx1201 - our card's sibling); 9165 measures Q8_PACKED + the batch
   stack exact and faster on Linux RDNA4 on their engine. The table's comment now says the two measurements are
   different sets and the 9070 XT A/B is owed; if the A/B shows Q8_PACKED regressing here, the row comes out
   alone (question 4's bisect arm).
4. **The survey report's 9165 "9-switch" list is only described, not diffed** (the diffs directory is not in
   this tree or its history). The five rows ported are the ones the report's ALREADY-HAVE table names as 1:1
   with our switches; if their diff surfaces a sixth mapping (e.g. a checkpoint-spread knob), it rides a
   follow-up, not this port.
5. **The sibling branch overlap.** `a7541159a6` (saguaro/q1-port-df2-qwen4) carries the identical 9169 hunk;
   whoever merges second should find this file's hunk already identical (verified: the patch applied at offset
   -31 and was committed unchanged). If the df2-qwen4 branch is rebased onto this one first, expect a clean
   take-ours on that hunk.
6. **The CHANGELOG's speed number is upstream's, not ours** (+15..65 % on their engine); the bullet says
   "upstream measured". If the manager's A/B lands a materially different number, the bullet should be reworded
   before the release, not by this port.

## 7. Housekeeping

Everything written is under this worktree; temp files and the up-strata report copy are in `scratch/`
(`scratch/report-up-strata.md`, `scratch/stubs/`, `scratch/hip_block_check.cpp`, `scratch/build/`,
`scratch/err*.txt`). No GPU, no engine, no nvidia-smi; no sub-agents; no questions asked; relative paths only
(the one absolute path used is the brief's `/opt/llm/saguaro/.venv/bin/python`); `git add` named paths only;
commits carry no Co-Authored-By / Claude-Session / Assisted-by lines; the Strata credit is in NOTICE.md and in
both code commits' bodies, per the plan.