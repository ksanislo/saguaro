# REPORT-glimmer-docs-142

Documents only, CPU only. No HIP/CUDA part: nothing in the plan touches engine code, and no card run was made.

## What changed

`docs/models/glimmer.md`
- Thinking bullet (now :79-84): named a sensible limit - ask for at least **16,384 tokens in `max_tokens`**, or set
  `thinking_budget` to 8,192 in the config when a client cannot. Grounds: thinking has no default limit
  (`tools/maya_quants.py:123-138`, `default_thinking_budget()` returns `NO_THINK_BUDGET = 0` for Glimmer), the server
  only rescues limits of 1024 tokens or fewer (`serve/server.py:1199, 7997`), and measured runs used 999-2,928
  thinking tokens (plain words) and over 6,000 (puzzle-like, 2 of 4 still thinking, `CHANGELOG.md:210-212`).
  `ANSWER_RESERVE = 32768` (`serve/glimmer_encoding.py:49`) is a memory claim, not a thinking budget, and was not used.
- Copies (now :64-66): a chat goes to the fastest copy and stays unless another is clearly faster - the old
  "each chat stays with the copy that holds it" overstated `serve/host_copies.py:15, 49` (holder kept unless another
  copy saves `MARGIN_S` = 1.0 s or more).
- Added parallel and saved conversations (:68-73): the setup writes `"parallel": 2`
  (`tools/glimmer/setup.py:279, 291`), and writes no `session_dir`, so saved chats are RAM-only, up to 64
  (`app/model_host/host_main.cpp:99`), lost on restart; `"session_dir"` persists them.
- Added `logprobs` under "Not supported yet" (:94): accepted but returns no entries and no error
  (`ref/FOLLOWUPS-141.md:117`).

`docs/models/nemochonk.md`
- Speeds bullet (now :17-19): dropped "Not tuned yet" and the stale "performance work comes in 1.4.1" line; the
  "~1 with unsloth's UD files" claim now says only UD-Q2_K_XL was measured (~0.9, `ref/FOLLOWUPS-141.md:45`); the
  other UD files are untested. No speed number was changed.
- Pictures (:13-16): the setup does not offer or download `mmproj-BF16.gguf` (it is held, `tools/nemochonk/models.json`
  `held_types`); the CPU-reader wording was kept, the file is now said to be downloaded by hand.
- Files table (now :40-47): rows reordered to the setup's first screen (Q2_K, then MXFP4,
  `tools/nemochonk/models.json:180-183`); sizes are now stated to be model file(s) only, with the shared 3.53 GB
  MTP head added to every pack.
- Added "Parallel chats and saved conversations" (:65-72): same facts as Glimmer, from
  `tools/nemochonk/setup.py:328, 343` (`parallel: 2`, no `session_dir`).
- Drafting (:81): corrected from "off unless the config asks" to on by default - `tools/nemochonk/setup.py:346-348`
  writes `"draft": 3` with the MTP head (host default is 0, `app/model_host/host_main.cpp:99`); `"draft": 0` turns it off.

`docs/MODELS.md`
- NemoChonk section (:515-517): "the model host serves no pictures" corrected to text-only as installed, pictures
  needing a file added by hand with a CPU reader (`models/nemochonk/model/nc_spec.hpp:354` serves the tower on the
  CPU; `serve/model_host.py:54-55` maps a hand-added `"mmproj"`). The "Speed figures for the release are not
  published yet" sentence was replaced by the page's early 4x T4 figures, so the two pages no longer contradict.

Checked against the code and left alone: Glimmer and NemoChonk file sizes and defaults
(`tools/glimmer/models.json`, `tools/nemochonk/models.json`), context/KV figures, sampling and effort defaults
(`tools/maya_quants.py:69-76`, `serve/families/glimmer.py`, `serve/families/mistral5.py`), the
`preserve_thinking` wording (`serve/frontend.py:56-61`), the `logit_bias` refusal (`serve/model_host.py:497-499`),
and NemoChonk's expert tiers (`models/nemochonk/model/nc_experts.hpp:1-6`).

## Tests

Run one at a time, CPU only:

- `tools/test_models_doc.py` - 6 tests, OK
- `tools/test_docs_new_engines` - 7 tests, OK
- `tools/test_setup_quant_choices` - 8 tests, OK (touches the model pages it audits)

## Speeds with no source found

None were changed. Every speed kept has a source in the repo: Glimmer 4x T4 37/62/80 (`CHANGELOG.md:196-197`) and
M2 Max 28.4/54.3/108 (`ref/FOLLOWUPS-141.md:116`); NemoChonk MXFP4 22.1 and Q2_K 8.0
(`ref/FOLLOWUPS-141.md:38`) and UD-Q2_K_XL ~0.9 (`ref/FOLLOWUPS-141.md:45`). The only unsourced speed that was found
was the old "about 1 with unsloth's UD files" generalisation, narrowed above to the one UD file measured.

## What still needs a card

- The 16,384 `max_tokens` / 8,192 `thinking_budget` guidance: confirm on a card that the 8,192 cap still gives
  complete answers on puzzle-like prompts.
- NemoChonk UD-Q3_K_XL and UD-Q8_K_XL speeds (untested), and any NemoChonk speed after the current performance work.
- Pictures by hand for NemoChonk (the CPU reader's speed), and any picture serving for Glimmer, which is not
  offered by the setup at all.
