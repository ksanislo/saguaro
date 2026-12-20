BLOCKED: the catalog's sha256 / exact-size / file-name pins (and the ggml-org + unsloth repo pins) cannot be filled from this worktree - they live only in the Hugging Face tree and in the manager's verified dl.log, both outside this run's reach, and the plan sanctions no download here.

# BLOCKED.md — gl1-6-setup: the catalog's pins, for the manager to fill

One sentence: tools/glimmer/models.json pins what the tree carries (the repo
meta-models/Muse-Glimmer-1.5-30B-GGUF at revision 916bf4e6737f, the model's file name
Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf, the §0 sizes in GB) but the files' exact byte sizes, their sha256, the
drafter's and mmproj's file names, and the ggml-org / unsloth repos' names, revisions and file pins are not
obtainable here - the rest of GL1.6 (the catalog, the setup side, the gate, the notice, the license install,
the 21 tests) is built, committed and green, and the gate holds every unpinned file so nothing can download or
be imported wrongly in the meantime.

## Why

- The plan's first bullet requires "sha256 + HF revision pinned in the catalog" (Q5: a published file, pinned,
  never re-quantized). The revision is the tree's (tools/glimmer/README.md; GL0.1 fetched at it). The sha256s
  are not: no published Glimmer file's sha256 exists anywhere in this worktree or its git history.
- They exist in two places this run may not touch: the Hugging Face tree at revision 916bf4e6737f (no network,
  and the plan says "No downloads"), and the manager's own fetch - the gl0-1 MANAGER-NOTE records "sha256
  VERIFIED against the repo's LFS ids (dl.log)" under /opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/ (the
  drafter's and mmproj's exact file names are there too; the note elides them as "dflash-...gguf,
  mmproj-...gguf"). /opt/llm is outside this worktree: reading it ends the run.
- The same ground twice before in this family: gl0-1-fixtures and gl0-2-loader wrote BLOCKED for the
  out-of-worktree slice fetch ("sanction the out-of-worktree fetch or run it"), and the manager ran it.

## What was tried

- The worktree: every Glimmer reference searched (tools/glimmer/, serve/, models/, ref/, CHANGELOG, spec.lock,
  the design/roadmap notes) - the only sha256 in the tree is the pinned chat template's (GL1.4's).
- The git history: `git log --all -S "Muse-Glimmer-1.5-30B-GGUF"` (three commits: the plan's addition, GL1.4's
  pin, GL0.1's report - no manifest), `-S "916bf4e6737f" -- "*.json"` (nothing), and every gl0/gl1 branch's
  tools/glimmer + models/glimmer (the fixture shas of tiny.py/goldens.py only - synthetic files, not the
  published ones). No branch carries a download manifest for the real files.
- The published repos' usual naming was not guessed into the catalog: a wrong repo name or sha in a pin is a
  wrong download, and Q5's rule is a published file pinned as published.

## What would unblock it

The manager fills the catalog's null fields (tools/glimmer/models.json) - the data is already in hand or one
lookup away:

1. The default pack (Q5's, on every host): the drafter's and mmproj's file names, the three GGUFs' exact byte
   sizes and sha256 - the dl.log has them verified against the repo's LFS ids at revision 916bf4e6737f.
2. The license files (LICENSE, USAGE_POLICY.md): names are in the catalog; pins optional (the house treats a
   LICENSE as having no published sha256 - the QFN MTP LICENSE; the catalog exempts them by name either way).
3. The `others` sets: ggml-org's and unsloth's repo names, revisions, file names, sizes and sha256 (the HF
   tree at their current commits).

After that, `tools/glimmer/setup.py`'s `entry()` builds (it refuses today, naming the repo@revision to fill
from), `download_gb()` feeds the existing free-disk check, and the pack downloads through the existing
sha-checked path - the gate (`pinned()`) and the tests (`tools/test_setup_glimmer.py`, incl. the synthetic
pinned-pack case) are already in place and need no change. Whether the gated-pending shape is acceptable until
the fill lands, or the pins must land before the job counts done, is the manager's call (REPORT-gl1-6-setup.md,
open questions); either way nothing unsafe can ship: an unpinned file is never offered.