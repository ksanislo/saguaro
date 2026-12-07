# REPORT - qwen4-mtp-graft (Qwen4-35B-A3B: Unsloth's updated MTP draft layer in 1.3.5)

Branch `saguaro/q1-qwen4-mtp-graft`, four commits on top of `saguaro/dev` (merge base `ec20e9978`):

| commit | what |
|---|---|
| `1ba512ff0` | the catalog pins the re-upload (`tools/qwen4/models.json`, `tools/test_setup_qwen4.py`) |
| `d713cf6ee` | the graft itself (`tools/qwen4_graft.py`, `saguaro.py`, `NOTICE.md`) |
| `421d1070d` | its unit tests (`tools/test_qwen4_graft.py`) |
| `722b2d8bf` | the CHANGELOG line (`CHANGELOG.md`) |

No GPU was touched: no engine build, no CUDA/HIP binary, no model load. All tests are CPU-only; the only network
traffic was Hugging Face's API and read-only byte-range probes of file heads (into `./scratch/`, git-ignored).

## What changed and why

Unsloth re-uploaded `unsloth/Qwen4-35B-A3B-GGUF` on 2026-12-07 (revision `85a51187d937d87d799be9a10fa30732ee31432c`
-> `400b9113d44de8dfb8541a690aebbeaf8f597d3b`) with an updated MTP (multi-token prediction) draft layer built into
every quant's shard 1 - the `blk.40` tensor block. Same file sizes, new bytes in the MTP block only. Ken's A/B
(mortar, RX 9070 XT, same engine, only `--mtp` changed, interleaved): median decode 105.0 -> 113.0 / 109.6 tok/s
(`/data/llm/logs/qwen4-mtp-20261207/ab.out`, outside this worktree, not read here).

Two audiences, two paths:

1. **New installs** - the catalog (`tools/qwen4/models.json`) now pins the new revision and the 22 changed files'
   sha256s (21 UD shard 1s + the standalone MTP drafter file; sizes unchanged, the UD shard 2s and the picture
   tower untouched). A setup downloads the current shards; `--mtp` stays shard 1 as today. The re-upload changed 24
   files in all: besides the 22 above, `BF16/`'s shard 2 and the unsloth-repo `Q8_0` folder's shard 1 - neither is
   offered by the catalog (its Q8_0 is ggml-org's, a different repo, pinned at `06c1bf24`) - and it added
   `MTP/README.md`, `MTP/graft_mtp.py` and four new standalone MTP drafter files (BF16, Q4_K, Q5_K, Q6_K; the
   catalog offers only the Q8_0 one). So they are not in the graft's table.
2. **Existing installs** - re-downloading a quant is 10-40 GB for the 0.5-1.7 GB of changed bytes, so `--update`
   now grafts (plan step 3): for every Qwen4 config's `--native` shard set and `--mtp` file,
   `tools/qwen4_graft.py` classifies the file by its sha256 against the table of 22 changed files (both revisions'
   sha256s, generated from the HF tree API):
   - **previous release** -> download ONLY the current file's header + its `blk.40` byte range (parsed from the
     GGUF's tensor table, exactly as Unsloth's `MTP/graft_mtp.py` does), check the file on disk is the previous
     release and the patched result is the current release (sha256, the same three hashes graft_mtp.py computes),
     patch in place (temp file beside it, `fsync`, read back against the downloaded bytes), delete the temp.
   - **standalone MTP drafter file** (ggml-org's Q8_0, the one quant whose model file carries no block - its whole
     body is the MTP block, so there is no range to graft) -> re-download whole into a temp, sha-check, `os.replace`
     in one step (the old file is kept until the new one is whole).
   - **current release** -> nothing (a `.maya-verified.json` record whose sha matches says so without a read;
     `sha256_checked` now records the matched sha, so a fresh download takes the same fast path).
   - **neither** (hand-made, another source) -> left as it is, with the `--download-model` re-download command.
   - **offline / any failure** -> the file from before is kept and it is said; a half-written file is never left.

`graft_qwen4_models` (saguaro.py, after the engine loop in `do_update`) collects the files from every Qwen4
config (deduped across configs), so one file is checked once however many configs name it. A failure is said, not
fatal: the code update itself happened.

## Files

- `tools/qwen4/models.json` - revision, 21 shard-1 sha256s, the MTP file's sha256; a note in the catalog about the
  re-upload and the graft.
- `tools/test_setup_qwen4.py` - the download-URL revision expectation moves with the catalog.
- `tools/qwen4_graft.py` (new) - `GRAFTS` (the 22 changed files: repo path, old/new sha256, size), `mtp_range`
  (the blk.40 range parser, ported), `session_kept`, `graft_file`, `refresh_mtp_file`, `graft_model_file`
  (classification + dispatch), `refresh_stamps` (the caches' records), `GraftRefused`.
- `saguaro.py` - `graft_qwen4_models` + its call in `do_update`; `sha256_ok` returns the matched sha256 (boolean
  callers unaffected) and `sha256_checked` records it in the VERIFIED book.
- `NOTICE.md` - the credit (below).
- `tools/test_qwen4_graft.py` (new) - 32 tests.
- `CHANGELOG.md` - the 1.3.5 line with the measured numbers.

## Saved conversations (plan step 5)

QFN binds a saved conversation to a fingerprint of each model file it used: the file's size plus its first and last
1 MiB (`engines/qfn/src/core/conversation_file.cpp`, `session_model_fingerprint`; the `--mtp` GGUF is one of the
files). A graft changes bytes inside a file, never its size or its sampled ends - **so the shard grafts keep saved
conversations.** Verified, not assumed: all 21 UD shard-1 heads were fetched (24 MiB each, `scratch/heads/`) and
the `blk.40` range is interior in every one (e.g. UD-Q4_K_XL: `[23421977696, 24015863904)` of 24719106144 -
`output.weight` and `token_embd.weight` follow the block), past both sampled ends. `session_kept()` says so per
file, and the update's message says it when a range would touch an end.

The one exception: the standalone MTP drafter file (ggml-org's Q8_0) is re-downloaded **whole** - its first and
last MiB change - so the conversations made with the old file ARE dropped. The update's message says exactly that.

## Caches derived from the model file (plan step 4)

What stays right without action:

- **the pack** (`tools/iq_pack.py`): `dense.bin` drops `blk.40.*` and `native_experts.txt` is limited to the
  trunk, so a pack's tensors never included the grafted bytes; the expert profile is routing-derived, not content-
  derived. A grafted file needs no pack rebuild.
- **the tokenizer folder** (`saguaro-qwen4`): reads metadata only, which the graft does not change.
- **no on-disk MTP cache exists for Qwen4**: the drafter is built in RAM at load from the `--mtp` GGUF
  (`engines/qfn/src/core/mtp.cpp`, `mtp_rt_from_gguf`).

What goes stale and is refreshed by the graft (`refresh_stamps` + `write_verified`):

- `.maya-verified.json` in the quant folder (saguaro.py's `VERIFIED`): the file's size+time record - rewritten with
  the new size/time and the matched sha256 after every patch.
- `sources.json` in the pack dir and in the tokenizer folder (saguaro.py's `stamp_pack`/`pack_stale`): the record
  of the model files' sizes+times at build - updated in place for the patched file (other entries untouched), so
  `pack_stale` does not call a good pack rebuilt-for-nothing.

## License

The repository `unsloth/Qwen4-35B-A3B-GGUF` is Apache License 2.0 (HF API), MIT-compatible. `tools/qwen4_graft.py`
ports the logic of its `MTP/graft_mtp.py` (the header walk, the three-hash old/new/read-back verification, the
in-place patch) - not a verbatim copy - and NOTICE.md carries the credit with the license line.

## Tests

| suite | result |
|---|---|
| `tools.test_setup_qwen4` (catalog, URLs) | 106 OK |
| `tools.test_qwen4_graft` (new: range parse, patched/already/neither/offline, whole re-download, records, table-vs-catalog, `--update` dispatch) | 32 OK |
| `tools.test_maya_pack_guard` + `tools.test_maya_import` (VERIFIED-record readers, after `sha256_checked`'s extra key) | with the above: 128 OK |
| `tools.test_update_cli` (`do_update` touched) | 37 OK |

All run `CUDA_VISIBLE_DEVICES=` (no GPU visible), no real downloads: every fetch is a mock over a synthetic GGUF
built in the layout the parser walks. Live checks that were done: the HF tree API at both revisions (the changed
file list and sha256s), and the 21 file-head probes above.

## Left for the manager (GPU / real installs)

- Run `./saguaro.sh --update` on a real install that holds a previous-release quant: watch the shard-1 graft
  (0.5-1.7 GB download, in-place patch, read back) and the engine rebuild around it.
- Confirm decode speed on the card after a graft (Ken's numbers are from his A/B, not from this branch).
- Confirm a saved conversation survives a real graft, and that the Q8_0 install's message about dropped
  conversations matches what its users see.
- The version line: VERSION is `1.3.5-dev`; the release manager dates the CHANGELOG section at release.

## Open questions

- Should the table grow if the catalog ever offers the re-upload's `BF16` or unsloth-repo `Q8_0` files? (Today it
  does not; `tools/test_qwen4_graft.py` checks the table against the catalog so the two cannot drift silently.)
- A config whose model files are missing: the graft says "not on this PC - nothing to graft" and moves on. If the
  manager would rather --update fail there, that is a one-line change in `graft_model_file`.
- `scratch/` (git-ignored) holds the probe artifacts (`graft_mtp.py`, `MTP-README.md`, `sha_table.json`,
  `grafts_table.txt`, the 21 heads, the smoke/integration scripts) - kept for the record; safe to delete.