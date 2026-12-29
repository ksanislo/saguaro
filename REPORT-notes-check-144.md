# REPORT-notes-check-144: the 1.4.4 notes say all of it, once - three items were missing, one doubled, none wrong

The plan's four steps: the audit of what a user can notice in `git log v1.4.3..HEAD` against the
"### Saguaro 1.4.4" section, the section rewritten into the plan's four blocks, the docs pages that name a changed
default checked, and the tests run.  Docs only - no code, no GPU.  The commit this work adds:

| commit | what |
|--------|------|
| `e19b1cfdf8` | step 2 - the section rewritten into the four blocks, the three missing items added, Ling's pictures said once |

## The history the audit read

`git log v1.4.3..HEAD` is 1590 commits, 242 merges.  v1.4.3 is not an ancestor of HEAD (the merge-base is
`3254f1b633`, 2026-12-26), so the release line diverged and `git diff v1.4.3 HEAD` - 414 files - was the authority
where the log was in doubt.  The section itself was last touched by the full pass `46c2c3632d` and the later edits
`aeaeeae56e` + `a0a948edac`, `435e264485` and `9f2c6a150f`.

## 1. Missing (added in `e19b1cfdf8`)

- **`SAGUARO_HOST_READ_COMPANY`** - `28b2823164` (merged `de177eda5b`).  The new off-by-default switch: a read that
  had company keeps short chunks for 20 s after the company left, so a cancelled chat's rest, sent again, does not
  wait a whole chunk.  Now one line in the switches block.  The same merge's lone-read gate (`13de49667e`) follows
  this switch's rule and needs no line of its own.
- **The cancelled-chat ordering fix** - `2e7443682e` (merged `de177eda5b`).  The model host ends a cancelled row
  before the next read's chunk, not a whole chunk after it (the log's 21 s late done); no switch, a plain ordering
  fix.  Now in Fixed.
- **`SAGUARO_GLM_HOST_DRAFT_BATCH`** - `2eab54cd42`, with the verify-window rollback of `3b3fa9b87f`.  The new
  off-by-default switch: one draft call drafts every conversation of a GLM step in groups instead of one conversation
  a step.  Now one line in the switches block, beside the analogous `SAGUARO_HY4_HOST_JOIN`.

## 2. Doubled (said once in `e19b1cfdf8`)

- **Ling reads pictures** - said twice in the draft: the five-port list's Ling sub-bullet "drafting with its MTP
  layer, and pictures" (`cf05508ddc`) and the standalone "Ling reads pictures" bullet (`2407dd0bc1`).  Resolved: the
  MTP drafting folded into the on-by-default Ling bullet, the standalone pictures bullet kept, the sub-bullet
  dropped.  The sub-bullet also sat in the "off by default" five-port list although Ling is on by default - moved
  with the fix.

Considered and kept (not doubled): Ling's "two chats are answered at once" (the P40 figure, Ling-specific) and the
"Two chats at once by default on the model host" bullet (the host-wide default) - different claims.

## 3. Wrong

None found.  The section's claims were checked against the code and the commits, and each is as the code has it: the
Hy4 refusals (`serve/families/hy4.py`), the DeepSeek and Inkling port details, `SAGUARO_IK2_HOST_JOIN` and
`SAGUARO_IK2_HOST_GIVE` (both on by default), the Ling host default (`serve/families/ling.py`, `3f6d1a0b83`), the
two-chats default (`ea6afedd2e`), the Mac Qwen-on-host gate (off; `serve/qfn_host.py`) and the Metal-only arena
give-back, the sampling defaults, and the Ling P40 figures (35 to 37 / 24 to 27, from `3f6d1a0b83`).

## 4. The docs (step 3)

Every page that names a changed default is right; nothing to change:

- **Ling on the model host:** `docs/models/ling-3.2-air.md` ("The engine" bullet) and `docs/SETTINGS.md` ("Which
  program serves the config") both name the one-or-two-NVIDIA-cards-under-Linux default and the `SAGUARO_LING_HOST=0`
  way back.
- **Two chats at once:** `docs/models/glimmer.md` and `docs/models/nemochonk.md` ("The setup answers two chats at
  once on each copy"), `docs/models/qwen4-35b-a3b.md` (the `--parallel 2` pictures note) and `docs/SETUP.md` (the
  Mac, one conversation) are consistent with the host default.  The design docs' parallel figures are test-harness
  numbers, not the product default.
- `README.md` names neither default.

## 5. The tests (step 4)

Run one at a time, CPU only, no GPU of any kind:

| module | result |
|--------|--------|
| `tools/test_repo_tidy.py` | OK (1 test) |
| `tools/test_docs_new_engines.py` | OK (7 tests) |
| `tools/test_docs_testing.py` | OK (4 tests) |
| `tools/test_gen_settings_doc.py` | OK (17 tests) |
| `tools/quality_check.py` | OK (bonus - reads CHANGELOG.md only as a measurement source) |

## GPU / HIP / CUDA

Docs only - no code touched.  No GPU tests owed, no HIP part, no CUDA build owed.