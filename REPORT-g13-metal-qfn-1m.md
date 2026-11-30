# G13 (1.2.5) - QFN's Mac context menu vs the 1M every other engine offers (parity audit A1 item 7)

**Verdict: step 3 of the plan. The Metal engine has the lazy K/V but not the YaRN, so the menu was NOT raised.**
`QFN_METAL_CONTEXTS` stays `[16384, 32768, 65536, 131072, 262144]` (saguaro.py:8768) and the 32 GB recommendation
stays 32768 (65536 at 96 GB+). What is missing, with file:lines, and the sized work are below; the engine change
becomes its own task, gated by a new test.

## Step 1: what the Metal engine actually does (read of engines/qfn/metal, no Metal build here)

**Lazy K/V: yes.** The decode window allocates the context-sized K/V, its scales and the pooled indexer rows with
`alloc_lazy` sized by `MAXC` (~`--max-context`, window.cpp:519) but never backed until written -
window.cpp:579-588: "a conversation's memory follows its length rather than --max-context" (the vision path the
same, :1710-1711; commit 821b603ee "the decode window's K/V grows with the conversation, as CUDA's elastic pools").
A 1M ceiling therefore costs no K/V at load on a 32 GB Mac, exactly as the mp1 audit said.

**YaRN: no - not the args, not the elastic switch.**

1. The window builds its OWN plain rotation table - cos/sin `[pos][32]` from `p * base^(-2i/64)` at
   engines/qfn/metal/src/engine/window.cpp:563-570 - and binds it to every kernel that rotates: window.cpp:851
   (decode attention), :1902 (vision path), :2419 (prompt) and prompt_chain.inc:236; the MSL kernels only read
   that host table (engines/qfn/metal/kernels/qsa.metal:20, the rotation at :61-75). window.cpp never reads
   `rope_scaling()` - no `--rope-scaling` / `--rope-scale` / `--yarn-orig-ctx` value reaches a Metal angle.
2. The shared host code's hand-over is inert on Metal: the process's resolved config lands in a host variable
   (engines/qfn/metal/src/engine/setup_host.cpp:114) and `rope_table_set` is a no-op - "the window keeps its own
   table" (setup_host.cpp:151; the file header :4-5: "On Metal none of these steers a kernel"). The YaRN table
   builder IS copied there (setup_host.cpp:126-150, ramp and ext_factor), but nothing on the Metal runtime path
   calls it. generate.cpp still prints its "rope scaling yarn, factor 4 ..." line (generate.cpp:4340-4360) -
   on Metal it would be a sentence about a table nobody reads.
3. The elastic per-conversation switch cannot exist on Metal today: every entry point it needs -
   `build_rope_table_range`, `rope_plain_rows`, `kv_q8_rerotate`, `kv_f16_rerotate`, `idx_pooled_rerotate` - is a
   `missing()` stub (engines/qfn/metal/src/engine/stubs_saguaro.cpp:66-78), and `missing()` stops the engine
   (exit 86, engines/qfn/metal/src/engine/missing.cpp:22). The stub file's header says it plainly: "the Mac
   config must not set it" (stubs_saguaro.cpp:8). generate.cpp:4315-4321 independently refuses
   `SAGUARO_YARN_ELASTIC=1` without the native rope + native QSA indexer kernels (CUDA/HIP), printing "the
   configured scaling stays in force" - which on Metal means the plain window table either way.

So the plan's two conditions are half met: lazy K/V holds, YaRN does not - raising the menu would offer a 1M that
runs on plain RoPE past 262144, a silently wrong context, not parity.

## Step 3: what changed (commit b4c0a8747)

- **saguaro.py** (one comment block at `QFN_METAL_CONTEXTS`, no functional change): why the menu stops at the
  trained 262144, the four file:lines above, and that raising it goes with the writer + the window, gated by the
  new test.
- **tools/test_setup_qfn.py** - new class `MacContextG13` (the plan's test: "the Mac menu reaches 1M only when the
  YaRN args are written"), driving `set_up_qfn_metal` with SetupFlow-style mocks on a 32 GB Mac:
  - `test_the_menu_stops_at_the_trained_context_while_the_window_rotates_plain`: the menu offered IS
    `QFN_METAL_CONTEXTS` and tops out at `QF.YARN_ORIG_CTX`; "recommended" stays on 32768 and the written
    `--max-context` is 32768.
  - `test_the_mac_menu_reaches_1m_only_when_the_yarn_args_are_written`: the written config at the largest offered
    context carries `--rope-scaling yarn / --rope-scale <ctx/262144> / --yarn-orig-ctx 262144` **exactly when**
    the menu grows past 262144 - today it must carry no `--rope-scaling` at all - and `SAGUARO_YARN_ELASTIC` is
    never written on Metal (it is the exit-86 story). Whoever raises `QFN_METAL_CONTEXTS` without teaching the
    Mac writer (and the window) the YaRN flips this test red; with them, it green-lights the growth.
- **docs/METAL.md**: the intro still said "Qwen-3.8-Flash-Next ... NVIDIA / AMD only for now", which the setup
  code contradicts (`set_up_qfn_metal`, `family_unavailable("qfn", "metal") is None` as the existing test asserts)
  - the sentence now names only DeepSeek and MiniMax, and a new paragraph is METAL.md's QFN **context line**: the
  Mac menu reaches the trained 262144, the 1M past it is the CUDA/AMD elastic-YaRN story the Metal window lacks,
  and the lazily-backed K/V means an unused context costs nothing.

## Tests (one module at a time, /opt/llm/saguaro/.venv/bin/python)

- `tools/test_setup_qfn.py`: 159 tests OK (1 skipped) - the baseline 157 plus the 2 new ones; ran green before
  the change too (157 OK).
- `tools/test_maya_metal.py` (the Mac setup test module): 26 tests OK, before and after.
- No Metal build or run was possible here (the plan says so): the audit is by reading engines/qfn/metal at this
  commit.

## What is missing, sized (this becomes the engine task that unlocks the 1M menu)

1. **A YaRN-aware rotation table in the Metal window** (the small part, ~a day + parity): the formula already
   exists host-side (setup_host.cpp:126-150); the window must build `cs_` from the resolved `RopeScaling`
   (window.cpp:563-570) - or keep a plain table plus a YaRN-level table like CUDA's `kRopeYarnOff` rows and let a
   conversation's absolute positions select it. Parity: engines/qfn/src/kernels/rope_parity.cpp covers the table
   math the same builder must match. A Mac run must show a needle held at 300K+ (the follow-up's card test).
2. **The elastic per-conversation switch** (the real project, multi-day): implement the five stubs
   (stubs_saguaro.cpp:66-78) over the window's own int8 K layout - a range table fill plus K/V re-rotation over
   `alloc_lazy` pages and the pooled indexer keys (new MSL kernels beside qsa.metal/qsa2.metal) - plus the
   generate.cpp:4315-4321 gate, which needs the Metal engine to report a native-rope/native-indexer equivalent
   before `SAGUARO_YARN_ELASTIC` can ever be set in a Mac config. Until 2 lands, a Mac at 1M would be YaRN from
   token one (static scaling), slightly duller than CUDA's plain-below-262K behaviour - worth saying in the
   follow-up's docs line.
3. **The eager tables that follow `--max-context`**: `cs_` is `8 B x (MAXC+16) x 32` allocated eagerly
   (window.cpp:530: ~64 MiB at 262K vs 256 MiB at 1M) and `mrope_` `12 B x (MAXC+16)` (:537, ~3 vs 12 MiB) - a 1M
   ceiling adds about 210 MB at load on any Mac. Small on 32 GB, but "costs nothing" is only true after these
   take the same `alloc_lazy` treatment (or the YaRN table rides the CUDA rope-grow scheme); note it in the
   follow-up.
4. **The Mac flow trusts `--context N` blindly**: `choose_context` returns a given `a.context` unvalidated
   (saguaro.py:2026-2027) and `set_up_qfn_metal` has no counterpart to the CUDA path's refusal of a non-64K-step
   / past-1M size (saguaro.py:8695-8700), so `--setup --backend metal --context 999999` writes
   `--max-context 999999` today - a past-262K config the plain window cannot honor even now. The follow-up should
   add the guard (refuse past the trained context while there is no YaRN; the CUDA rule after there is).

**Ken's test step (for the follow-up, once the window rotates with the config):** set the Mac's context to 1M,
start it, and compare the load's memory line against a 262K start - the window's K/V line must stand unchanged
(lazy backing), with only the two eager tables grown (~+210 MB until item 3 lands), and a needle past 300K tokens
must be held and answered.

## Files

- changed: saguaro.py (comment), tools/test_setup_qfn.py (MacContextG13), docs/METAL.md (intro + context line)
- added: this report.

## Open questions

1. Is the follow-up scoped as static-YaRN-only first (item 1 + the writer + the menu, quality dull below 262K
   versus the CUDA box) or held for full elastic parity (items 1-3)? The plan's parity rule reads "every engine
   offers up to 1M", which favours the two-step route; the docs line drafted here can carry "YaRN from the first
   token" until item 2 lands.
2. Should the `--context` guard (item 4) ship now, ahead of the engine work? It is three lines in
   `set_up_qfn_metal` mirroring saguaro.py:8695-8700 and one refusal test, and until it lands the setup can be
   talked into writing a config whose context the engine cannot honor.
3. Session files past 262K saved by the CUDA engine carry a YaRN identity the plain Mac engine refuses
   (session_dir.cpp's yarn-retry branch, per commit ac87ee8bd) - park/restore across backends above 262K wants a
   sentence in the follow-up's plan (conversation-park between a CUDA box and a Mac).
