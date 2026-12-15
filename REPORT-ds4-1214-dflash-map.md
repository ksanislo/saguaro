# ds4-1214-dflash-map - the converter now maps the real 1214 dflash file's six top-level tensors

Plan: `./PLAN-ds4-1214-dflash-map.md`. Base: `saguaro/q1-ds4-1214-pack` (its REPORT is in the tree). Branch
`saguaro/q1-ds4-1214-dflash-map`, three commits, one per step (converter, tests, this report).

Worked **off-card and inside the worktree**: no GPU, no engine, no CUDA/HIP binaries, nothing outside the worktree
read, listed or written (the test runs with `TMPDIR=scratch` so even the tests' own temp files stay in-tree). The
real dflash file is on the manager's cards, so the conversion is verified against a synthetic GGUF carrying the real
file's exact names and shapes, and the real-file command is below for the manager.

## What the six UNMAPPED tensors are

The manager's `--list` (`ref/dflash-list.txt`, 78 tensors) showed six tensors outside the `blk.N.` blocks that
`map_name()` did not know. All six have an engine counterpart - none is droppable - and all six now map:

| dflash tensor | type, ggml dims | -> engine name | why |
|---|---|---|---|
| `fc.weight` | Q8_0 [15360, 5120] | `mtp.0.main_proj.weight` | the seed projection: 15360 = 3 target layers (37..39) x 5120; `dspark_ref.py:171` runs the taps `[n, 3*D]` through `main_proj.T`, and the engine reads `mtp.0.main_proj` on every block device (`ds4_model.cu:8508`) |
| `enc.output_norm.weight` | F32 [5120] | `mtp.0.main_norm.weight` | the norm the seed's projection is RMS-normalised by (`dspark_ref.py:171`); the engine reads it as F32, `g.dim` values (`ds4_model.cu:8509`) |
| `output_norm.weight` | F32 [5120] | `mtp.<last>.norm.weight` | the drafter's final norm (`d_norm`), normalising the last block's output before the head (`dspark_ref.py` xn); the engine reads `mtp.<n_mtp-1>.norm.weight` F32 (`ds4_model.cu:8456`) |
| `conf_proj.weight` | F32 [5376, 1] | `mtp.<last>.confidence_head.proj.weight` | 5376 = 5120 + 256 = dim + markov rank; the engine reads F32 of `g.dim + g.d_rank` values under that name (`ds4_model.cu:8493`), and `dspark_ref.py:350` indexes it `[0]` (torch [1, 5376], matching) |
| `markov_w1.weight` | BF16 [256, 129280] | `mtp.<last>.markov_head.embed.weight` | the table the previous token's row indexes (torch [129280, 256] = vocab x rank); the engine requires BF16 (`ds4_model.cu:8495-8501`, `ds4_packinfo.cpp:293`) |
| `markov_w2.weight` | BF16 [256, 129280] | `mtp.<last>.markov_head.head.weight` | the head factor multiplying the embed row into the logits bias (`dspark_ref.py:366-370`); the engine requires F16/BF16 (`ds4_model.cu:8496-8503`) |

`<last>` is the file's own highest `blk.N.` (3 blocks here -> `mtp.2.`), taken by `convert()` / `listing()` from the
file's tensors, not fixed - a two-block file's final norm would land at `mtp.1.norm.weight`.

**The one inferred pair**: `markov_w1` / `markov_w2` -> `embed` / `head`. Both are [vocab, rank] BF16, so shapes
cannot tell them apart and no file in the tree names the pair's order. The mapping follows the repo's other dflash
reader's convention - `src/ik2/ik2_draft.hpp:12` "markov_w1[prev]": w1 is the table indexed by the previous token,
which is the embed's role - plus the w1-before-w2 order. Swapping them would load without error (same shapes and
dtypes) and silently scramble the drafts, so it is the first thing the manager's confirmation below checks.

## What changed

| file | change | commit |
|---|---|---|
| `tools/ds4/drafter_pack_gguf.py` | the `TOP` table + `map_top()` for the six top-level tensors; `convert()` and `listing()` compute `last` from the file's `blk.N.` tensors and dispatch top-level names through `map_top()`; the module docstring documents the mapping and the engine's line refs | `f12852b2bc` |
| `tools/test_drafter_pack_gguf.py` | `REAL_TOP` - the real file's six tensors by name and ggml dims; a test converting them (with three small `blk.N.attn_q_a` blocks) and checking the six mapped names, dtypes and torch-order shapes ([5120, 15360], [1, 5376], [129280, 256] x 2); a test that `<last>` is the file's own (two-block and no-block cases); the refusal test extended to a top-level unknown name | `67e1359834` |

Unmapped names are still refused and listed, never guessed - the contract is unchanged, only wider.

## Tests run (CPU only)

- `TMPDIR=scratch python -m unittest tools.test_drafter_pack_gguf -v` - **Ran 10 tests, OK** (the 8 existing plus
  the two new). The heavy test writes a ~216 MB synthetic GGUF (the real shapes as filler) under `scratch/` and
  cleans up after itself.
- A `--list` smoke on a synthetic file with the real names: all six show their mapped `mtp.*` names, 0 UNMAPPED.

No GPU test was run or needed for the mapping itself. **Left to the manager** (all need the real file / cards):

1. `python tools/ds4/drafter_pack_gguf.py --dflash <the real dflash gguf> --list` - expect 0 UNMAPPED (the six
   above are exactly the ones the plan's `ref/dflash-list.txt` showed).
2. The real conversion + pack: `python tools/ds4/drafter_pack_gguf.py --dflash <the real dflash gguf> --out <the
   model folder>/dspark` (the file at `/opt/llm/models/...` is outside this worktree, so the path is the manager's
   to fill in), then the pack build and an engine run with the drafter on the cards - the first run that reads
   `mtp.0.main_proj.weight`, `mtp.0.main_norm.weight`, `mtp.<last>.norm.weight`,
   `mtp.<last>.confidence_head.proj.weight` and the markov pair through `ds4_model.cu`'s loader.
3. The embed/head order confirmation: `python tools/ds4/dspark_ref.py --dump <dump> --shards <the 1017 drafter
   shards> --pack <the pack> --head` - its greedy-chain agreement over the real engine's drafts settles the
   `markov_w1`/`markov_w2` pair (open question 1).

## Open questions

1. **The markov pair's order** (above): w1 -> embed, w2 -> head is inferred from `ik2_draft.hpp`'s convention, not
   from the 1214 file itself; manager confirmation 3 settles it. If it comes back swapped, the fix is two lines in
   `TOP`.
2. Whether the engine's `mat()` accepts the Q8_0 `fc.weight` as-is on every card generation (`mat_bf16` reads
   Q8_0; `ds4_model.cu:3806-3812`) - CPU reasoning says yes, the first real drafter run confirms.