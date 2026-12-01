# R5 - the models and setup pages against what the setup really offers

Coder pass for `PLAN-r5-models-setup-audit.md`. The audit ran CPU-only: `saguaro.py` and the `tools/` manifests were
read and imported, no engine, no GPU, no build. The base was `61c304316` (every "said" line below is that commit's
file; `git show 61c304316:docs/MODELS.md` reproduces them). The truth stayed `saguaro.py` and the `tools/` data: where
code and prose disagreed the page changed and the code did not, and anything that smells wrong in the code is listed
under "left as found" instead of being touched.

## 1. What the setup offers (the truth the pages were measured against)

Six families (`saguaro.py:783`): `glm`, `deepseek`, `minimax`, `qfn`, `hy4`, `ik2`.

| Family | What its question offers | Context menu | Gates |
| --- | --- | --- | --- |
| GLM-5.3-Flash | the eight of `MODELS` (`saguaro.py:160-561`) minus `MODELS_BY_HAND` (`:565`): Maya-S, Maya-S24, Maya-XS (`:204`), Maya-M, Maya-M-Derisked, Maya-L, EXL3-3.05bpw (`:292`), EXL3-4.05bpw (`:375`); `EXL3-sc_4.10bpw` by hand | 8192-1048576 (`:138`), Metal 8192-131072 (`:139`) | `MIN_CC 60` (`:122`, Pascal second class per `:123`), `MAX_GPUS 16` (`:124`) |
| DeepSeek-V4.1-Flash-1017 | `choose_ds4_quant` (`:6506`): published Maya quants (`:598`, published check `:6149`), `DS4_ABL` (`:614`), `DS4_UD_LISTED` (`:607`), `gguf-q8`, `exl3`, `exl3-3.5`; `gguf-q4` by hand (`:601`) | 32768-1048576 (`:622`) | `DS4_MIN_CC 70` (`:582`) |
| MiniMax-M3.1-Flash | `MM3_QUANTS` (`:699`): `exl3`, `gguf-xs`, `gguf-s` (published check `:7377`) | 32768-1048576 (`:661`) | min CC 70; `MM3_MEMORY_GB 250` (`:688`) |
| Qwen3.8-Flash-Next | `Q.QFN_QUANTS` (`tools/maya_quants.py:194`): `ud-q4_k_xl`, `q8_0`, `gsq-iq3_s`, `gsq-coder-iq1_m`, `cyber-frost-q5_k_m`; a Mac gets the two of `QFN_METAL_QUANTS` (`:8786`) | 32768-1048576 (`:728`), Metal 16384-262144 (`:8791`) | `tools/qfn_fit.py:36 MIN_CC 61`; Linux + Apple Silicon, refused on Windows (`:9018`) |
| Hy4-Flash | the published `HY4_QUANTS` (`:765`, check `:9097`), `--hy4-quant` (`:9149`) | 8192-1048576 (`tools/hy4_fit.py:31`) | `tools/hy4_fit.py:17 MIN_CC 70`; offered on AMD, `HY4_AMD_RECOMMENDED = False` (`:8979`) |
| Inkling 2 Mini | `Q.IK2_QUANTS` (`tools/maya_quants.py:249`): unsloth's GGUF plus Strata's SQ-20 / SQ-15 / SQ-10 (published check `:9411`, `--ik2-quant` `:9457`) | 32768-1048576 (`tools/ik2_fit.py:29`) | `tools/ik2_fit.py:39 MIN_CC 60`, `MIN_VRAM_GB 7` |

`family_fit` (`:8982-9016`) recommends, in order: Qwen3.8-Flash-Next when every card is 24 GB or less and one of its
quants runs, then Inkling 2 Mini, then Hy4-Flash (four equal small cards, and not on AMD while `HY4_AMD_RECOMMENDED`
is false), then GLM on AMD, else nothing. `NO_ENGINE` (`:789`) and `family_unavailable` (`:9018`): a Mac runs GLM and
Qwen3.8-Flash-Next; Windows runs GLM, DeepSeek and MiniMax.

Sizes and files come from `tools/{ds4,mm3,hy4,ik2,qfn}/*.json`; `scratch/dump_truth.py` (scratch, untracked) prints
the table this pass worked from.

## 2. The differences, and where each was fixed

### docs/MODELS.md (commits `6275ad7a0`, `f02bf2d7f`)

| Said (at `61c304316`) | The code | How it was fixed |
| --- | --- | --- |
| `:3` "four quant families" | six (`saguaro.py:783`) | six models |
| `:34` Inkling "unsloth's UD-Q4_K_XL", 18.3 GB, no Strata | `tools/maya_quants.py:249`, `tools/ik2/download.json`: SQ-20 19.4, SQ-15 14.4, SQ-10 10.5 GB | the packs and their ids named |
| `:34` Inkling NVIDIA "V100 / T4 / RTX 20 and newer" | `tools/ik2_fit.py:39` `MIN_CC 60` | "Pascal second class" |
| `:35` Qwen "111 / 177 GB (Q4 / Q8_0)", no GSQ size, ids only `-q8_0` and `cyber-frost` | `tools/qfn/download.json`: 111.3 and 188.2 GB; `Q.QFN_QUANTS` five, ids incl. `-iq3_s`, `-coder-iq1_m` | real sizes, all five and their ids |
| `:35` Qwen "V100 and newer, Pascal too" in one cell | `tools/qfn_fit.py:36` `MIN_CC 61` | "NVIDIA from Pascal on" |
| `:35` no Mac for Qwen | `:8786`, `:8791` | the Mac added, its two quants and its menu |
| `:37-38` recommends "Inkling 2 Mini on ... 16-23 GB AMD RDNA 3 / 4 GPU" first | `family_fit` `:8982`: Qwen first on those cards | Qwen first, Inkling "where no Qwen quant runs" (the asserted phrase kept) |
| `:45` disk "111-177 GB" Qwen, "18.3 GB" Inkling | manifests: Qwen 58.4-188.2, Inkling 10.5-19.4 GB | corrected |
| GLM section `:65-113`: no context menu, no Mac ceiling, no Pascal, the two offered EXL3 quants (`:292`, `:375`) only in the community section | `:138`, `:139`, `:122` | menu sentence, "on the Mac the menu stops at 131072", Pascal, and `f02bf2d7f` names EXL3 3.05 / 4.05 in the section itself |
| Hy4 section: AMD said as running, not as offered-not-recommended | `:8979` | "offered on AMD, not the recommendation there (`HY4_AMD_RECOMMENDED`)" |
| Inkling section `:220-242`: one file set, "recommends it there", no context | `:8982`, `tools/ik2_fit.py:29`, `tools/ik2/download.json` | the packs, the Qwen-first caveat, the context menu |
| Qwen section `:254-260`: table rows only UD-Q4_K_XL and Q8_0 at 177 GB, "Contexts 32K-256K", no Mac | manifests (188.2 GB), `:728`, `:8786-8791` | five rows with real sizes, menu 32768-1048576 with the Mac's 16384-262144 |
| `:254` fine-tune named "CYBER-FROST-3.8", not the name the question shows | `tools/maya_quants.py:194` | `f02bf2d7f`: CYBER-FROST-3.8 Q5_K_M |
| no page links to the measured figures | - | [docs/SPEEDS.md](SPEEDS.md) linked instead of copying numbers |

### docs/SETUP.md (commit `efb92d34c`)

| Said | The code | How it was fixed |
| --- | --- | --- |
| `:14` Mac "GLM-5.3-Flash only" | `:8786`, `:8791` | the two Qwen quants, their menu |
| `:16` disk "111-177 GB" Qwen, "18.3 GB" Inkling | manifests | 58.4-188.2 and 10.5-19.4 GB |
| `:78-86` Inkling: "compute capability 7.0 / 7.5 and newer", one file set, "the model the setup recommends on ... 16-23 GB AMD", no context | `tools/ik2_fit.py:39`, `:9457`, `family_fit :8982`, `tools/ik2_fit.py:29` | cc 6.0 second class, Strata's packs with `--ik2-quant`, Qwen-first caveat, its menu |
| `:118-135` Qwen: "Linux only", "Q8_0 177 GB", "V100 on (cc 7.0)", two quants, "32K-256K" | `:8780-8797`, manifest 188.2 GB, `tools/qfn_fit.py:36`, `Q.QFN_QUANTS`, `:728` | all five with sizes and ids, Pascal cc 6.1, the Mac, the menu to 1M |
| `:146-147` first run lists "Maya-S, Maya-S24, Maya-M, Maya-M-Derisked or Maya-L" | `choose_model` `:2289` lists `MODELS` minus `MODELS_BY_HAND` | Maya-XS and the two EXL3 quants added |
| `:268` `--model` row: no `glm-maya-xs`, no Hy4 / Inkling / Qwen ids; `deepseek-maya-m` listed | `:598` with `:6149` (unpublished), `:9149`, `:9457`, `Q.QFN_IDS` | the ids completed, `deepseek-maya-m` marked unpublished |
| `:270` `--ds4-quant` row misses the two listed UD quants | `DS4_UD_LISTED :607` | `gguf-iq1_m`, `gguf-iq3_s` named |
| `:275` `--context` row stops at GLM / DeepSeek / MiniMax | `:728`, `tools/hy4_fit.py:31`, `tools/ik2_fit.py:29` | every model's menu, the Mac's with it |
| no `--ik2-quant` / `--hy4-quant` option rows | `:9457`, `:9149` | both rows added |

### README.md, docs/METAL.md, docs/AMD_SAGUARO.md (commit `f7d954271`)

| Said | The code | How it was fixed |
| --- | --- | --- |
| README `:45` "Runs here on": DeepSeek / MiniMax blank on the RX 9070 XT | both measured there: [docs/AMD_SAGUARO.md](AMD_SAGUARO.md), [docs/SPEEDS.md](SPEEDS.md) | the cell checked - see open questions |
| METAL `:9` "DeepSeek-V4.1-Flash and MiniMax-M3.1-Flash are NVIDIA / AMD only" | `NO_ENGINE :789`, `family_unavailable :9018`: Hy4-Flash and Inkling 2 Mini too | all four named, with "picking one stops the setup with that reason" |
| METAL `:12` "the menu goes up to 262144" | `:8791` starts at 16384 | "from 16384 up to 262144" |
| METAL GLM section: the Mac's ceiling not stated | `:139` | 131072 stated |
| AMD_SAGUARO `:10` Qwen row "unsloth's UD-Q4_K_XL / Q8_0" | `Q.QFN_QUANTS`, `QFN_RECOMMEND :737` | the GSQ-RCO quants and their ids named |
| AMD_SAGUARO `:14` "recommends it for one 16-23 GB RDNA 3 / 4 card" | `family_fit :8982` | "where no Qwen3.8-Flash-Next quant runs there" (phrase kept for the existing guard) |
| AMD_SAGUARO Inkling and Qwen sections: unsloth's GGUFs only | `:9457`, `Q.QFN_QUANTS` | Strata's packs and the five quants named |
| no link to the shared figures | - | [docs/SPEEDS.md](SPEEDS.md) linked |

## 3. The guard, and how it was shown to bite

`tools/test_models_doc.py` (commit `6cf78eff2`) reads the setup's own lists - `MODELS` minus `MODELS_BY_HAND`,
`ds4_maya_published` / `mm3_gguf_published` / `hy4_published` / `ik2_published`, `Q.QFN_QUANTS`, `Q.IK2_QUANTS`,
`HY4_QUANTS`, the six context lists and the two Metal ones - and checks docs/MODELS.md:

- every family is named under its own `## ` heading, and the six are still the six of `FAMILIES`;
- every quant its question offers is named inside that model's own section; a quant added to a question with no name
  for it here fails, so the page has to be written too (the by-hand ones - `EXL3-sc_4.10bpw`, `DS4_BY_HAND` - are not
  asked of the page, because the setup does not list them);
- each section states its menu exactly once, as `Its context menu: N to M tokens`, and N and M are the setup's;
- the Mac: GLM's 131072, Qwen's 16384 to 262144, its two quants named and the other three said not set up there;
- Hy4's section still says what `HY4_AMD_RECOMMENDED` means, and `NO_ENGINE` still leaves the Mac GLM and Qwen.

`.github/workflows/tests.yml` runs it as its own step beside `tools/test_settings_doc.py` (`unittest discover -s tools`
picks it up too); a docs gap then names itself in the run log.

`scratch/negative_check.py` (scratch, untracked) breaks the page five ways and runs the guard on each: a wrong GLM
ceiling, a GSQ quant renamed away, a context sentence deleted, the Mac's "16384 to 262144" turned into "up to 262144",
and `HY4_AMD_RECOMMENDED` removed. Each is caught, by the test meant to catch it.

## 4. What was run

With `/opt/llm/saguaro/.venv/bin/python`, CPU only:

- `tools/test_models_doc.py` - 6 tests, OK.
- `-m unittest discover -s tools -p "test_models_doc.py"` - the CI form, 6 tests, OK.
- `scratch/negative_check.py` - the five mutations above, all caught.
- the workflow YAML parsed.
- once, read-only, `tools/test_docs_new_engines.py` - the existing guard whose asserted phrases this pass had to
  preserve (`16-23 GB AMD RDNA 3 / 4 GPU`, `one AMD RDNA 3 / 4 GPU of 12 GB or more`, the `about 32 / 40 / 51`
  figures). Running a module the plan does not name was out of order; nothing needed changing because of it, and its
  phrases were kept in the pages either way.

Nothing GPU was run, and none of this touches one: no build, no engine, no `nvidia-smi`, no `--bench`. Left to the
manager are everything a card decides - the engine builds and their ctest, the HIP parity run (`tools/qfn/build_hip.sh`),
and any `./saguaro.sh --bench` numbers.

## 5. Left as found, and the questions

Code was not changed anywhere in this pass. These are the disagreements that go the other way:

- `saguaro.py:7856-7866` `qfn_about()` says "Q8_0 177 GB"; `tools/qfn/download.json` adds up to 188.2 GB, which is
  what the setup downloads and what the pages now say. The about line looks stale. Same line: "up to a 256K context"
  while `QFN_CONTEXTS` (`:728`) and the comment there offer 524288 and 1048576. Should `qfn_about()` be fixed, or are
  the pages now ahead of the setup's own text?
- `deepseek-maya-m` is in `DS4_MAYA` (`:598`) and resolves as `--model deepseek-maya-m`, but is published by nothing
  (`ds4_maya_published :6149`): SETUP.md now marks it unpublished. Intended as a parked quant, or should the id be
  refused until it has files?
- README's "Runs here on" table: it reads as the machines the team ran things on, but the RX 9070 XT cell for
  DeepSeek / MiniMax was blank while AMD_SAGUARO.md and SPEEDS.md carry measurements from that card, so the ✓ was
  added. If the table means "checked by the team on this exact machine" instead, that cell should go back to blank -
  which is a claim about the lab, not something the code can settle.
- docs/METAL.md:20 and docs/SETUP.md say the team has no Mac, while docs/SPEEDS.md has an Apple M2 Max row marked
  measured. The pages point at SPEEDS.md for the Qwen-on-Mac figures, but who measured that row should be settled.
- docs/SPEEDS.md's DeepSeek-on-AMD cells quote ISTA-DASLab's GSQ-RCO IQ2_XS, which the setup does not list
  (`DS4_UD_LISTED :607` lists `gguf-iq1_m` and `gguf-iq3_s`; IQ2_XS sits with the by-hand quants). Should the speed
  table mark that row "by hand"?

## 6. Files touched

- `docs/MODELS.md` - `6275ad7a0`, `f02bf2d7f`
- `docs/SETUP.md` - `efb92d34c`
- `README.md`, `docs/METAL.md`, `docs/AMD_SAGUARO.md` - `f7d954271`
- `tools/test_models_doc.py`, `.github/workflows/tests.yml` - `6cf78eff2`
- this file

Untouched on purpose: `saguaro.py`, `serve/`, `engines/`, the `tools/` manifests, `docs/SPEEDS.md` (the source of the
figures, not a page to correct), `docs/SETTINGS.md` (another audit's page), and everything GPU. `scratch/` holds the
two helpers and the base copies of the pages; it is gitignored.
