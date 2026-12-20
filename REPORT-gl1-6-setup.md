# REPORT-gl1-6-setup.md — GL1.6: Muse Glimmer in the stock setup

Branch `saguaro/q1-gl1-6-setup` on `saguaro/q1-gl1-4-server-family` (`e1bc2ca97`). Plan:
PLAN-gl1-6-setup.md (row GL1.6 of ref/PLAN-glimmer.md §7, its §§0/2/5/6), ref/DECISIONS-ken-glimmer.md
binding (Q5 (a): Meta INT4 Q4_K + its dflash + mmproj the default on every host, ggml-org/unsloth importable
as published, ggml-org Q8_0 on mangonel only; Q16: LICENSE + USAGE_POLICY.md next to the model, the two-line
download notice; Q17: Glimmer stays an extra model, never the default; Q2: no stopgap - Glimmer is served only
once GL1 ships). CPU only throughout: no GPU, no engine, no card, no download, no `nvidia-smi`.

Two rounds, one per the manager's pin supply. The first built the setup side with the catalog's pins null
behind the house's published gate (the tree carries no sha256 / exact sizes; the manager's verified pins were
outside this run's reach) - green but gated, with BLOCKED.md naming the gap. The manager supplied the pins
(`ref/hf-pins-20261220.txt` - the HF API, each repo's main revision, every `.gguf`'s exact size + LFS sha256),
dropped BLOCKED.md (`06a37f4ee`), and said "fill the catalog from that file only; carry on." The second filled
the catalog from that file and adapted the module and the tests to the filled shape.

Commits (named paths, plain messages, no attribution lines):

| commit | what |
|---|---|
| `145466314` | the catalog: `tools/glimmer/models.json` (pins null behind the gate) |
| `d68f11244` | the setup side: `tools/glimmer/setup.py` |
| `142f67d9e` | the tests: `tools/test_setup_glimmer.py` (21 OK, gated) |
| `0f5458c18` | BLOCKED.md - the pin gap (the manager dropped it, `06a37f4ee`) |
| `888a92d72` | fill the catalog's pins from `ref/hf-pins-20261220.txt`; adapt the module + tests (23 OK) |
| (this one) | this report |

## What was built

**1. The catalog (`tools/glimmer/models.json`).** The family's published files, pinned as published (Q5: never
re-quantized, no Saguaro-made quant). Every pin is the manager's (`ref/hf-pins-20261220.txt`), cross-checked
against that file entry by entry (all match):

- **The pin.** meta-models/Muse-Glimmer-1.5-30B-GGUF at the full revision
  `916bf4e6737f6e99751310a7d4c569f21da516aa` - the tree's own pin `916bf4e6737f` (`tools/glimmer/README.md`;
  GL0.1 fetched at it) is its prefix. The license: Apache-2.0 + the Muse Glimmer Usage Policy.
- **The Q5 default on every host**: Meta's INT4 Q4_K pack - the model
  (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`), its DFlash-2 drafter
  (`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, Q4_K) and the mmproj
  (`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`) - each pinned by name + exact size + sha256, at the sizes
  ref/PLAN-glimmer.md §0 records (15.69 / 1.88 / 1.66 GB).
- **The per-host offer.** The four hosts the plan names - mangonel (4x T4, 251 GiB, cuda/sm_75), mortar (the
  9070 XT 16 GB, 96 GiB, hip/gfx1201), Paul (the P40, cuda/sm_61), the Mac (M2 Max 32 GB, metal) - each with
  the plan's §6 pre-engine fit figures (3.47 / 12.80 / 13.89 / 14.60 GiB a card) and its one-line reading.
  mangonel alone carries the `extra`: ggml-org's **Q8_0 pack** - model + dflash + mmproj Q8_0 (the manager's
  note names all three, so the high-accuracy option is whole, Q5).
- **Importable as published (Q5).** `others`, per repo, files keyed by their repo path as `[size, sha256]` (the
  house's shape, as tools/hy4/download.json's): ggml-org (`4d7120d7c927...`, 8 files - Q8_0 / Q4_K_M / BF16 and
  their dflash + mmproj) and unsloth (`ed6648bec621...`, 23 files - UD-IQ2_XXS 10.7 GB .. UD-Q6_K_XL 26.3 GB,
  Q8_0, BF16, NVFP4, and the `dflash/` + `mmproj/` trees). 34 published files in all, matched by
  `--import-model` on size and sha256. No Saguaro-made quant anywhere (the tests pin that no recipe key exists
  at any depth); unsloth's NVFP4 files target Blackwell FP4 tensor cores - not our cards (ref/PLAN-glimmer.md
  §5) - carried only so a copy on hand is recognised, never offered.
- **Q17**: `never_default: true`. **Q16**: `license_files` (the repo's `LICENSE` + `USAGE_POLICY.md`, installed
  next to the model) and the two-line `notice`.

**2. The setup side (`tools/glimmer/setup.py`).** Written so it only needs the family's registered name (the
brief's base note): the engine is GL1.1's (`saguaro-glimmer`, named in `ENGINE`, not in this tree yet), the fit
is the engine's `--plan --json` (`ENGINE["planner"] = True`, as Qwen4's and QFN's are - saguaro.py's
`setup_plan_check` asks the engine where there is one), and everything else reads the catalog:

- `default_pack()` / `offered_for(host)` / `extra_files(ref)` / `license_entries()` - the offer (the Q5 default
  on every host, the host's extras resolved from their `"repo-id/repo-path"` refs, the license files);
- `others()` / `importable()` - the per-repo importable sets, and the flat list of every published GGUF (the
  pack + ggml-org's + unsloth's) for `--import-model` to match by size and sha256;
- `pinned()` / `unpinned()` / `downloadable()` / `download_gb()` / `entry()` - **the gate** (Q5): a file is
  offered for download only with its name, its exact size and its 64-hex sha256 - the house's published gate,
  as tools/hy4/download.json's - so nothing unpinned is ever offered. With the manager's pins filled the Q5
  pack and mangonel's Q8_0 pack download through it (mangonel: 8 offered, 53.9 GB). `entry()` (the
  `offer_download` shape `hy4_entry` builds) records each file's source repo + revision (mangonel's entry draws
  from both Meta's and ggml-org's). The license files are exempt by name (the house's LICENSE handling -
  nothing to match on, as the QFN MTP LICENSE);
- `url()` - the file's Hugging Face address at its pinned revision (the downloader's shape);
- `notice()` / `license_files()` / `install_licenses()` - Q16: the two lines at download and the repo's
  LICENSE + USAGE_POLICY.md copied next to the model (idempotent; a source missing a file installs what it has);
- `fit(host)` + the model's own figures (`WEIGHTS_GIB` 13.89, `EMBED_GIB` 0.70, `DRAFTER_GIB` 1.74,
  `MMPROI_GIB` 1.55 streamed per encode - Q9, `KV_GIB_PER_M` 4.06 INT4 as trained - Q3, `LOCAL_RING_MB` 82,
  `CONTEXT_MAX` 1048576) - ref/PLAN-glimmer.md §§3/6;
- `about()` - the model row for when the family is registered (Q17's extra model, the engine, the license, no
  speed claim - G3 has not measured);
- `python tools/glimmer/setup.py [--table]` prints the offer, the gate's state and the importable sets per host.

**3. The tests (`tools/test_setup_glimmer.py`)** - below.

## Decisions and readings (for the manager)

- **The pins are the manager's, filled from `ref/hf-pins-20261220.txt` only.** The first round left the
  catalog's pins null behind the gate (the tree carries no sha256 / exact sizes - searched: the tree, `git log
  -S` over all history, every gl0/gl1 branch's `tools/glimmer` and `models/glimmer`; the manager's verified
  pins were in a `dl.log` under `/opt/llm/`, outside this run's reach, and the plan sanctions no download).
  BLOCKED.md named that gap. The manager supplied the pins and dropped BLOCKED.md; this round filled the
  catalog from that file alone (the manager's instruction) and cross-checked every entry against it. The gate
  (`pinned()`) is unchanged and still holds any file whose name, size or sha256 is missing or malformed - so
  the published-gate guarantee survives the fill: nothing unpinned can ever be offered or downloaded.
- **mangonel's Q8_0 option is the whole pack.** The manager's note names it as model + dflash + mmproj Q8_0
  (`Muse-Glimmer-1.5-30B-Q8_0.gguf` + `dflash-...-Q8_0` + `mmproj-...-Q8_0`), so the catalog's `extra` carries
  all three refs, not the model alone - the high-accuracy option is whole (Q5). mangonel's offer is therefore
  the Meta Q4_K pack (the default) and the ggml-org Q8_0 pack (the option): 8 files, 53.9 GB, both packs'
  sources recorded per file. Which pack a run loads is the wiring's call when the family is registered; the
  catalog declares what is offered.
- **The family is not registered in `families/ORDER`, and the model question does not offer it yet.** Two
  reasons, both the plan's own: Q2 (no stopgap - Glimmer is served only once GL1 ships, and the engine is not
  in this tree), and `families/` may hold only registered descriptors (tools/test_family_descriptors.py), so
  registering would force the full interactive wiring (the model row, `exe_for_target`, `NO_ENGINE`, the docs)
  onto a family with no engine - the Ling-wiring scale this S-sized job is not. The setup side is written so
  the registration is the hook: `FAMILY = "glimmer"`, `ENGINE` names `saguaro-glimmer` and declares the
  planner, `maya_quants.family_of` already reads that exe stem (GL1.4's row), and the catalog + module + gate
  are what the wiring reads. When GL1.1's engine merges, registering the family is the one line plus the model
  row `about()` waits in.
- **The license files are the repo's, not vendored, and stay name-only.** The manager's pin file pins every
  `.gguf` but no LICENSE or USAGE_POLICY.md, so the catalog keeps naming them as `license_files` (exempt from
  the sha gate by name - the house treats a LICENSE as having "no published sha256: nothing to match on", as
  the QFN MTP LICENSE); the download brings them down and `install_licenses()` puts them next to the model
  (Q16). Fabricating Meta's `USAGE_POLICY.md` text would be wrong; the repo's own file is the download's.
- **The fit is the engine's, the figures are the plan's.** `ENGINE["planner"] = True` declares the fit path the
  plan names ("Fit via the existing `--plan` path"); the catalog's host figures and the module's constants are
  ref/PLAN-glimmer.md §§3/6's pre-engine numbers, labelled as such - the setup's fit check asks the engine
  (`setup_plan_check`) once it ships, and the per-host defaults come from G3 (the plan's row), not from here.
- **Download sizes and the free-disk check** ride the existing path: `download_gb(host)` is the offer's size in
  the shape `offer_download` reads (`m["download_gb"]`), and the disk check there (`free < remaining + 3`) is
  unchanged - the module feeds it, it does not reimplement it.

## Tests run, with results (CPU only, one at a time)

- `tools.test_setup_glimmer` — **Ran 23, OK**: the catalog entries (the full revision `916bf4e6737f...` and its
  tree prefix cross-checked against `tools/glimmer/README.md`, the Q5 default pack's name/size/sha256 with §0's
  sizes on every host, Q17 never the default, Q5 no Saguaro-made quant - no recipe key at any depth, every
  `others` repo an external one whose files are `[size, sha256]` pins, `importable()`'s 34 published files, Q16
  the two license files + the two-line notice); the per-host offer (the four hosts with the plan's §6 profiles,
  ggml-org's whole Q8_0 pack on mangonel only, the default pack + both license files on every host, an unknown
  host refused); the sha pinning (the gate holds an unpinned pack and `entry()` refuses it - on a synthetic
  `unfilled()` catalog, naming the repo@revision to fill from; `pinned()` needs the name + exact size + 64-hex
  sha with the license files exempt by name; a partly-pinned pack downloads only the pinned file; the real
  catalog's pinned pack builds mangonel's entry - 6 GGUFs from two repos, 53.86 GB, per-file sources - and the
  URL is at the full pinned revision); the notice and the license install next to the model (idempotent, a
  partial source installs what it has); the fit (§3's model figures, §6's per-host figures, the engine named and
  its `--plan` the planner); the model row (Q17, the engine, the license, no speed claim).
- **The gate's teeth, by mutation**: giving mortar the Q8_0 extra fails the mangonel-only case; dropping a Q8_0
  file from mangonel's extra fails the pack and entry-builds cases; corrupting the model's sha256 fails the
  entry-builds case (the format-only pack test correctly still passes - `"0"*64` is valid hex); all pass again
  on the restored catalog (the perturbations were backed up under `scratch/` and reverted, the tree clean before
  the commit).
- Regression sanity (not plan-named, run to catch collateral - the job is `tools/glimmer/` + its test, no
  shared file touched): `tools.test_family_descriptors` — **Ran 20, OK** (the `families/` registry unchanged, as
  intended); `py_compile` clean on the module.
- `tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
  /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`: **91 of 91 clean** (the brief's standing
  check - this job adds no HIP/CUDA source, so the baseline is the expected 91/91).

Nothing under `scratch/` is committed. No GPU test ran (the job has none); the GPU-owed list below.

## What the manager's later checks must prove (the manager's)

This job runs nothing on a card and owes no GPU test of its own (Python only). What comes with the family,
listed so nothing is dropped:

1. **The family's registration + setup wiring** with GL1.1's engine (the model row, `families/`, the download
   step calling `install_licenses()` + the notice, the `--plan` fit check, and whether mangonel's two packs are
   offered as alternatives or both downloaded) - the hook this job leaves.
2. **G3's per-host defaults** (the plan's row): mangonel's TP4 vs TP2 x 2, mortar's Q8a vs Q8b (the drafter's
   place), the Q8_0 option's speed - the catalog's host figures are the plan's estimates until then.
3. **GL1.7's card harness rows** (G2 KL per offered file, the needle, the load-based parity test) - ref/
   PLAN-glimmer.md §7; none of it is this job's.

## Open questions

- (resolved) The catalog's pins: filled from the manager's `ref/hf-pins-20261220.txt` (every entry
  cross-checked); BLOCKED.md dropped (`06a37f4ee`). The gate still holds any file not pinned.
- (resolved) The ggml-org / unsloth repo names and revisions: named in the manager's file (`ggml-org/...` @
  `4d7120d7c927...`, `unsloth/...` @ `ed6648bec621...`); the catalog carries them, guessed at nothing.
- (resolved) The license files' pins: the manager's file pins every `.gguf` but no LICENSE / USAGE_POLICY.md, so
  they stay name-exempt (the house's LICENSE handling). If the manager wants them sha-pinned like the GGUFs, the
  fields are there.
- Whether mangonel's two packs (the Meta Q4_K default and the ggml-org Q8_0 option) are offered as alternatives
  or both downloaded is the wiring's call when the family is registered - the catalog declares what is offered,
  and `download_gb` here is the conservative total.