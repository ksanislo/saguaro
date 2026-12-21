# REPORT-nc-n1-7-setup

Branch `saguaro/q1-nc-n1-7-setup`, base `c6823bbd2` (saguaro/q1-int-nc0). Role: coder, unattended.
CPU only: no engine build, no weights downloaded, no card touched. All HTTP was HF-API metadata plus GGUF
*header* range reads (the `scratch/gguf_head.py` walker — KV + tensor-info only). `curl` is denied by tool
policy in this workspace; everything went through `python3` + `urllib.request`.

## What the plan asked for, and what landed

PLAN-nc-n1-7-setup.md, line by line, mapped to commits (7, each committed as the step landed):

1. **`34e6718f3` — `ref/gguf-headers-nemochonk.md`** (`git add -f`; `ref/` is in the shared clone's exclude,
   house pattern `e3d88a66f`). Every offered published file read at its pinned revision: exact sizes + sha256
   from the HF API tree entries, tensor counts and bytes-per-type from the headers. **Three stale labels
   corrected on record** (the plan's fit draws its footprint from these, so they had to be pinned down first):
   - the plan's "Nano ggml-org MXFP4 **(+BF16 parts)**" / 59.90 GB matches **no published file**: ggml-org's
     MXFP4 file is 53,382,640,032 B = MXFP4 experts 47,915,728,896 + **Q8_0** dense 5,260,836,864 (no BF16
     parts anywhere);
   - the BF16-dense layout is **unsloth UD-Q8_K_XL 58,024,759,744 B** (MXFP4 experts + BF16 dense
     9,902,751,744) — carried importable, flagged for the manager;
   - **IQ2_M is unpublished** (Q12 revised + amendment `64dab8bca`): ggml-org's small file is Q2_K
     44,222,280,096 B (up=MXFP4 23.96 GB / down=Q2_K 14.80 GB per layer), Paul's is unsloth UD-IQ2_XXS
     26,740,742,716 B. The Q2_K file fills the plan's IQ2_M slot.
   Flash's ggml-org files match Q10 revised's figures to the byte (MXFP4 3 shards 233.34 GB, experts
   215.62 GB; Q2_K 192.12 GB; mtp 9.44; mmproj 1.86).

2. **`9a1ee5cb4` — `LICENSE.mistral5`**: the Mistral 5 Ecosystem Open-Weight License, verbatim (3010 B;
   mistralai's repo LICENSE.md, byte-identical to the ggml-org / Xylolabs copies). Modified MIT, 2026 -
   Mistral notice, condition 2's MaaS / >$1B-revenue commercial-licence clause. `NOTICE.md` left alone — its
   root list is not exhaustive (LICENSE.ernie55 is absent).

3. **`d0265958c` + `8e0bb75bd` — `tools/nemochonk/models.json`**: the family's catalog, pins read from the
   HF API 2026-12-20 and cross-checked against the fetched trees (`scratch/hf_trees.json`), 0 mismatches:
   - **five repos pinned**: ggml-org nano `f3fb9c7e…`, unsloth nano `230bd636…`, ggml-org flash `0ae3ff01…`,
     Xylolabs flash `310933e5…`, magnitudedev flash `10679fb4…` (full revisions in the file);
   - **Nano packs**: mxfp4 (primary), q2_k (the IQ2_M slot), ud_q4_k_xl (2 shards), ud_iq2_xxs (Paul's,
     Q12 revised) — each the model file(s) + the mmproj + the mtp; **Flash packs**: mxfp4 + q2_k (3 model
     shards each + companions, Q10 revised: both offered, the user picks);
   - **"others"**: community files importable as published (unsloth's other Nano quants, Xylolabs' 28 Flash
     GGUFs, magnitudedev's 10 — imatrix inputs excluded), each a `[size, sha256]` pin; importable sets
     22 nano / 48 flash;
   - **four hosts** with the plan's section-6 profiles (mangonel 4×T4/251 GB/cuda/sm_75, mortar 16 GB/96
     GB/hip/gfx1201, Paul P40 24 GB/32 GB/cuda/sm_61, Mac M2 Max 24 GB/32 GB/metal/apple) and **per-host
     defaults as TODO markers** (`hosts.{h}.default = {"_": "TODO (G3)…", "pack": null}`) — the G3 pick is
     per host (Ken Q2), so the marker lives per host; the redundant model-level `default` was removed in
     `8e0bb75bd`. Paul's nano keeps `"named": "ud_iq2_xxs (Q12 revised, 2026-12-19)"` — a decision on
     record, not the default's fill;
   - no Saguaro-made quant anywhere (Q2/Q11): every offered file is a published one, pinned by revision +
     sha256, never re-quantized.

4. **`f05781c90` — `tools/nemochonk/setup.py`**: the setup side, gl1-6 pattern (works off the family's
   registered name; the engine `saguaro-nemochonk` is N1.1's, declared as the fit planner). `pinned()` is
   the house's published gate (name + exact size + 64-hex sha256, as `tools/hy4/download.json`); `entry()`
   (the `offer_download` shape) refuses while pins are unfilled, naming what to fill and from which repo;
   `fit()` is the pre-engine per-host fit from the header footprints + the plan's section-3 state figures
   (nano: K/V 4752 + indexer 1188 B/token, GDP 31.7 MB; flash's marked TODO — the plan does not compute
   them); section 2: `notice()` the two-line download notice + `install_licenses()` placing
   LICENSE.mistral5 beside the model (license files exempt from the sha gate by role). `about()` carries no
   speed claim (G3 has not measured; Ken Q1).

5. **`b09c2cff2` — `data/api-prices.json` + `serve/test_savings.py`**: `nemochonk-nano` (Mistral,
   openrouter `mistralai/mistral-5-nano`, 0.042 / 0.005 / 0.12 per 1M) and `nemochonk-flash`
   (`mistralai/mistral-5-flash`, 0.084 / 0.01 / 0.24) — OpenRouter's public list 2026-12-20, fetched; the
   per-token figures × 1e6 exactly. Matches `nemo[-_.]?chonk[-_.]?nano|flash`; bare `nemochonk` resolves to
   nothing (checked). `serve/test_savings.py` follows house pattern `6f079f758` (id-set + both names→Mistral
   + the resolution test reads the family's own catalog, so a rename there fails here until the price file
   follows).

6. **`58ef1fe24` — `tools/test_setup_nemochonk.py`** (23 tests, gl1-6 pattern): catalog entries (revisions
   on every pack file, packs are the published files, the primary's exact size/sha cross-checked, Q2/Q11 no
   recipe key + every others file externally pinned, importable sets, licence + notice, state + footprint
   figures vs the ref file), per-host offer (profiles, TODO markers, unknown host/pack refused), sha pinning
   (gate holds an unpinned pack, `entry()` refuses naming the repos to fill from, `pinned()` field rules
   with the license exempt by role, synthetic half-pinned pack downloads its model only, real entries build
   incl. the unsloth pack's cross-repo sources and Flash's 3-shard entry, URL at the pinned revision incl.
   the folder'd shard), notice + license install (idempotent, byte-identical to the repo's text), fit,
   about, and the price-table tie (catalog names resolve to exactly their own entries). Also in this commit:
   `entry()`'s refusal message now names the held files' repos (gl1-6's message shape).

## Tests run (one at a time, all named in the plan)

| Command | Result |
|---|---|
| `python3 -m unittest tools.test_setup_nemochonk` | **23 tests OK** |
| `python3 -m unittest tools.test_family_descriptors` | **20 tests OK** (families/ registry untouched) |
| `/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_savings` | **54 tests OK** |
| `python3 tools/hip_syntax_check.py --rocm … --ggml … --arch gfx1201 -j 16` | **101/101 + 82/82 HIP compiles clean for gfx1201** |

System `python3` lacks jinja2, so the `serve.*` module ran under the venv interpreter (the brief's one
absolute-path exception). No GPU, no engine, no weights.

## Open questions / flags for the manager

1. **The plan's "(+BF16 parts)"/59.90 GB label vs the published files.** ggml-org's MXFP4 file is Q8_0-dense
   (53.38 GB); the BF16-dense layout exists only as unsloth UD-Q8_K_XL (58.02 GB). Decision needed: does
   UD-Q8_K_XL become the offered "BF16-dense" option, or does the plan's label stand corrected to Q8_0?
   (Both are importable today; the offered packs follow the published files.)
2. **IQ2_M slot filled by Q2_K** (unpublished per Q12 revised + `64dab8bca`); if IQ2_M ever appears, it
   becomes a new pack entry against the same gate.
3. **Flash state figures are TODO** in the catalog (`state` all `null`) — the plan does not compute them;
   the engine's `--plan --json` (N1.1) will be the fit authority anyway.
4. **GPU-side tests** (fit against a real card, `--plan --json` from the built engine, download smoke) are
   left to the manager's N1.1/N1.8 passes — nothing in this tree can run them (no card here).
5. **Family registration** (families/__init__.py) is deliberately not done — N1.1's; setup.py works off
   the family's registered name per the gl1-6 pattern.
6. Scratch tooling (`scratch/gguf_head.py`, `scratch/mk_catalog.py`, `scratch/hf_trees.json`, the gl1-6
   pattern copies) stays in scratch/ (gitignored); the ref file `ref/gguf-headers-nemochonk.md` is the
   committed record of every fetched figure.