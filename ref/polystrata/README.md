# ref/polystrata - the PolyStrata sources this roadmap reads

The plan's reference clone (`/data/llm/ref/polystrata`) is off-limits from this worktree, so the
material the roadmap cites was taken from the copy of it seeded into this worktree at
`ref/polystrata/` (manager-seeded, 12-03; not a git checkout - no `.git`, no setup.py, no serve/).

Upstream: https://github.com/simplexai-labs/PolyStrata (MIT License). The engine is the Strata
lineage our `engines/qfn` is a port of (docs/UPSTREAM.md SS5); the snapshot carries release notes
through 0.2.7 (app/Terminal 0.2.7, engine packages 0.1.52) and bench-results through 2026-11-28.

What is kept here (added with -f past the shared ref/ exclude, the house way, like n3's ref/gemma4):

- `engine/src/poly/` - the whole `strata-poly` engine as seeded: the shared `engine.cpp` /
  `engine.hpp` / `main.cpp`, the per-architecture files (`qwen35`, `gemma4`, `glm5next`,
  `deepseek4`, `lfm2moe`, `flint`, `kolibri1`, `laguna`, `inkling2`), the shared kernels
  (`mmq*.cu`, `fattn*.cu`, `kernels*.cu`, `gdn_mma*.hpp`, `spill.cpp`, ...) and their tests.
- `docs/BACKENDS.md` - which model runs on which engine, the sizes, the Engine-hook table, the
  architecture-to-class map, the registry.
- `docs/MODELS.md`, `docs/DETAILS.md` (chunked GDN prefill, staged-expert MMQ size classes,
  streaming stage copies), `docs/Q8_KV.md` (which architectures take `--kv q8_0`),
  `docs/AMD_HIP.md` (strata-poly on AMD, beta, per-card status).
- `docs/models/{lfm25,flint,kolibri,groot,clover,tiel,minicpmv,inkling,glm,deepseek,ornith,qwen36,qwen38}.md`
  - the per-model pages: license lines, sizes, PolyStrata's measured speeds. English only.
- `docs/release-notes-0.2.7.md` - the snapshot's version anchor.

What was dropped: `docs/bench-results/` (41 MB of raw run data), `docs/media/` (20 MB), the
translations (`*.de/es/fr/ja/pt-BR/zh-CN.md`), `docs/history`, `docs/paper`,
`docs/terminal-previews`, and every seeded file not named above. Nothing kept was edited: the kept
files are byte-identical to the seeded copy.

No code of ours was touched; nothing here builds. The roadmap that cites these files is
`ROADMAP-polystrata.md` in the repo root.
