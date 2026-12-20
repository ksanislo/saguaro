# REPORT-gl1-6-setup.md — GL1.6: Muse Glimmer in the stock setup

Branch `saguaro/q1-gl1-6-setup` on `saguaro/q1-gl1-4-server-family` (`e1bc2ca97`). Plan:
PLAN-gl1-6-setup.md (row GL1.6 of ref/PLAN-glimmer.md §7, its §§0/2/5/6), ref/DECISIONS-ken-glimmer.md
binding (Q5 (a): Meta INT4 Q4_K + its dflash + mmproj the default on every host, ggml-org/unsloth importable
as published, ggml-org Q8_0 on mangonel only; Q16: LICENSE + USAGE_POLICY.md next to the model, the two-line
download notice; Q17: Glimmer stays an extra model, never the default; Q2: no stopgap - Glimmer is served only
once GL1 ships). CPU only throughout: no GPU, no engine, no card, no download, no `nvidia-smi`.

Commits, one per step (named paths, plain messages, no attribution lines):

| commit | step |
|---|---|
| `145466314` | 1 — the catalog: `tools/glimmer/models.json` |
| `d68f11244` | 2 — the setup side: `tools/glimmer/setup.py` |
| `142f67d9e` | 3 — the tests: `tools/test_setup_glimmer.py` |
| (this one) | 4 — the report |

## What was built

**1. The catalog (`tools/glimmer/models.json`).** The family's published files, the way the house's manifests
carry them (the `_` doc key first):

- **The pin.** meta-models/Muse-Glimmer-1.5-30B-GGUF at revision `916bf4e6737f` - the tree's own pin
  (`tools/glimmer/README.md`; GL0.1 fetched at it; the manager's fetch note on the gl0-1 branch verifies the
  files' sha256 against the repo's LFS ids). The license: Apache-2.0 + the Muse Glimmer Usage Policy.
- **The Q5 default on every host**: Meta's INT4 Q4_K pack - the model
  (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, the tree's name from GL0.1's fetch note), its DFlash-2 drafter (Q4_K)
  and the mmproj - at the sizes ref/PLAN-glimmer.md §0 records (15.69 / 1.88 / 1.66 GB).
- **The per-host offer.** The four hosts the plan names - mangonel (4x T4, 251 GiB, cuda/sm_75), mortar (the
  9070 XT 16 GB, 96 GiB, hip/gfx1201), Paul (the P40, cuda/sm_61), the Mac (M2 Max 32 GB, metal) - each with
  the plan's §6 pre-engine fit figures (3.47 / 12.80 / 13.89 / 14.60 GiB a card) and its one-line reading;
  mangonel alone carries the `ggml-org-q8_0` extra (Q5's high-accuracy option).
- **Importable as published (Q5).** `others`: ggml-org's Q8_0 (29.6 GB), Q4_K_M (19.3 GB) and BF16, and
  unsloth's UD-IQ2_XXS (10.7 GB) .. UD-Q6_K_XL (26.3 GB) and Q8_0 - external repos' files, matched by
  `--import-model` on size and sha256. No Saguaro-made quant anywhere in the catalog (Q5: never re-quantized);
  the tests pin that no recipe key exists at any depth.
- **Q17**: `never_default: true`. **Q16**: `license_files` (the repo's `LICENSE` + `USAGE_POLICY.md`, installed
  next to the model) and the two-line `notice`.

**2. The setup side (`tools/glimmer/setup.py`).** Written so it only needs the family's registered name (the
brief's base note): the engine is GL1.1's (`saguaro-glimmer`, named in `ENGINE`, not in this tree yet), the fit
is the engine's `--plan --json` (`ENGINE["planner"] = True`, as Qwen4's and QFN's are - the setup's fit check,
saguaro.py `setup_plan_check`, asks the engine where there is one), and everything else reads the catalog:

- `default_pack()` / `offered_for(host)` / `extra_files()` / `license_entries()` - the offer (the Q5 default on
  every host, the host's extras, the license files);
- `pinned()` / `unpinned()` / `downloadable()` / `download_gb()` / `entry()` - **the gate** (Q5): a file is
  offered for download only with its name, its exact size and its 64-hex sha256 - the house's published gate,
  as tools/hy4/download.json's - so nothing the repo's tree has not pinned yet is ever offered; `entry()`
  (the `offer_download` shape `hy4_entry` builds) refuses while the pins are unfilled, naming the repo@revision
  to fill from. The license files are exempt by name (the house's LICENSE handling - nothing to match on, as
  the QFN MTP LICENSE);
- `url()` - the file's Hugging Face address at the pinned revision (the downloader's shape);
- `notice()` / `license_files()` / `install_licenses()` - Q16: the two lines at download and the repo's
  LICENSE + USAGE_POLICY.md copied next to the model (idempotent; a source missing a file installs what it
  has);
- `fit(host)` + the model's own figures (`WEIGHTS_GIB` 13.89, `EMBED_GIB` 0.70, `DRAFTER_GIB` 1.74,
  `MMPROI_GIB` 1.55 streamed per encode - Q9, `KV_GIB_PER_M` 4.06 INT4 as trained - Q3, `LOCAL_RING_MB` 82,
  `CONTEXT_MAX` 1048576) - ref/PLAN-glimmer.md §§3/6;
- `about()` - the model row for when the family is registered (Q17's extra model, the engine, the license, no
  speed claim - G3 has not measured);
- `python tools/glimmer/setup.py [--table]` prints the offer and the gate's state per host.

**3. The tests (`tools/test_setup_glimmer.py`)** - below.

## Decisions and readings (for the manager)

- **The family is not registered in `families/ORDER`, and the model question does not offer it yet.** Two
  reasons, both the plan's own: Q2 (no stopgap - Glimmer is served only once GL1 ships, and the engine is not
  in this tree), and `families/` may hold only registered descriptors (tools/test_family_descriptors.py), so
  registering would force the full interactive wiring (the model row, `exe_for_target`, `NO_ENGINE`, the docs)
  onto a family with no engine - the Ling-wiring scale this S-sized job is not. The setup side is written so
  the registration is the hook: `FAMILY = "glimmer"`, `ENGINE` names `saguaro-glimmer` and declares the
  planner, `maya_quants.family_of` already reads that exe stem (GL1.4's row), and the catalog + module + gate
  are what the wiring reads. When GL1.1's engine merges, registering the family is the one line plus the
  model row `about()` waits in.
- **The pins the tree does not carry are null, and the gate holds them (BLOCKED.md).** The catalog pins the
  revision and the model's file name (both the tree's); the files' exact sizes, their sha256, the drafter's
  and mmproj's names, and the ggml-org / unsloth repos' names, revisions and pins are not in the worktree or
  its history (searched: the tree, `git log -S` over all history, every gl0/gl1 branch's `tools/glimmer` and
  `models/glimmer`) - the manager's fetch verified the sha256 against the repo's LFS ids in a `dl.log` under
  `/opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/` (the gl0-1 MANAGER-NOTE), outside this run's reach, and
  no download was sanctioned here (the plan's "No downloads"). Rather than defer that silently, the catalog
  carries the house's published-gate shape: the fields exist, null until filled, and `pinned()` /
  `downloadable()` / `entry()` hold every unpinned file - nothing can download or be imported until the pins
  fill, so the gap can never cause a bad download. **BLOCKED.md** (committed with `git add -f`) names the gap,
  why it is blocked here, what was tried, and what unblocks it: the pins filled from the repo's tree at
  `916bf4e6737f` (the manager's `dl.log` has the three GGUFs' verified sha256; the HF tree carries the rest).
- **The license files are the repo's, not vendored.** Meta's `USAGE_POLICY.md` text is not in the tree
  (ref/USAGE_POLICY.md, which ref/PLAN-glimmer.md §2 names, was never added), and its LICENSE file was not
  read here; fabricating either would be wrong. Both are files of the pinned repo (the manager's fetch note
  lists them beside the GGUFs), so the catalog names them as `license_files`, the download brings them down,
  and `install_licenses()` puts them next to the model (Q16). The Apache-2.0 text needs no vendoring once the
  repo's LICENSE file is the download's.
- **The fit is the engine's, the figures are the plan's.** `ENGINE["planner"] = True` declares the fit path the
  plan names ("Fit via the existing `--plan` path"); the catalog's host figures and the module's constants are
  ref/PLAN-glimmer.md §§3/6's pre-engine numbers, labelled as such - the setup's fit check asks the engine
  (`setup_plan_check`) once it ships, and the per-host defaults come from G3 (the plan's row), not from here.
- **Download sizes and the free-disk check** ride the existing path: `download_gb(host)` is the offer's size
  in the shape `offer_download` reads (`m["download_gb"]`), and the disk check there (`free < remaining + 3`)
  is unchanged - the module feeds it, it does not reimplement it.

## Tests run, with results (CPU only, one at a time)

- `tools.test_setup_glimmer` — **Ran 21, OK** (0.04 s): the catalog entries (the repo + the tree's revision
  pin cross-checked against `tools/glimmer/README.md`, the Q5 default pack with §0's sizes on every host, Q17
  never the default, Q5 no Saguaro-made quant - no recipe key at any depth, every `others` set an external
  repo's published-file entries, Q16 the two license files + the two-line notice); the per-host offer (the four
  hosts with the plan's §6 profiles, ggml-org's Q8_0 on mangonel only, the default pack + both license files on
  every host, an unknown host refused); the sha pinning (the real catalog downloads nothing but the license
  files - `download_gb` 0.0 everywhere, `entry()` refuses naming the repo@revision to fill from, `pinned()`
  needs the name + exact size + 64-hex sha with the license files exempt by name, a synthetic pinned pack
  downloads with its entry building files/sha256/sources/download_gb, the URL at the pinned revision); the
  notice and the license install next to the model (idempotent, a partial source installs what it has); the
  fit (§3's model figures, §6's per-host figures, the engine named and its `--plan` the planner); the model
  row (Q17, the engine, the license, no speed claim).
- **The gate's teeth, by mutation**: giving mortar the Q8_0 extra fails the mangonel-only case; pinning the
  model file fails the gate-holds case; both pass again on the restored catalog (the perturbations were
  reverted with `git checkout`, the tree clean before the commit).
- Regression sanity (not plan-named, run to catch collateral - the job is three new files, no shared file
  touched): `tools.test_family_descriptors` — **Ran 20, OK** (the `families/` registry unchanged, as intended);
  `py_compile` clean on both new modules.
- `tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
  /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`: **91 of 91 clean** (the brief's standing
  check, run as GL1.4 ran it - this job adds no HIP/CUDA source, so the baseline is the expected 91/91).

Nothing under `scratch/` is committed. No GPU test ran (the job has none); the GPU-owed list below.

## What the manager's later checks must prove (the manager's)

This job runs nothing on a card and owes no GPU test of its own (Python only). What comes with the family,
listed so nothing is dropped:

1. **The catalog's pins** (BLOCKED.md): the sha256 + exact sizes + the drafter's/mmproj's file names from the
   repo's tree at `916bf4e6737f` (the `dl.log` has the three GGUFs verified), and the ggml-org / unsloth
   repos' names, revisions and file pins - after which `entry()` builds and the pack downloads through the
   existing sha-checked path.
2. **The family's registration + setup wiring** with GL1.1's engine (the model row, `families/`, the download
   step calling `install_licenses()` + the notice, the `--plan` fit check) - the hook this job leaves.
3. **G3's per-host defaults** (the plan's row): mangonel's TP4 vs TP2 x 2, mortar's Q8a vs Q8b (the drafter's
   place), the Q8_0 option's speed - the catalog's host figures are the plan's estimates until then.
4. **GL1.7's card harness rows** (G2 KL per offered file, the needle, the load-based parity test) - ref/
   PLAN-glimmer.md §7; none of it is this job's.

## Open questions

- Whether the gated-pending catalog shape (null pins + the house's published gate) is acceptable until the
  manager fills them, or the pins must land before the job counts done - BLOCKED.md puts the question; the
  gate makes either safe (nothing downloads unpinned).
- The ggml-org / unsloth repo names: ref/PLAN-glimmer.md §0 names the publishers but not their repos; the
  catalog leaves `repo`/`revision` null rather than guess (ggml-org's and unsloth's GGUF repos follow their
  usual naming, but a guess in a pin is a wrong download - the manager's fill settles it).
- Whether the license files' own pins matter: the house treats a LICENSE as having "no published sha256:
  nothing to match on" (the QFN MTP LICENSE); this catalog does the same (exempt by name). If the manager
  wants them sha-pinned like the GGUFs, the fields are there.