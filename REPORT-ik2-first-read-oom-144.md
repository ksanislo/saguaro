# REPORT-ik2-first-read-oom-144: saguaro-ik2 runs out of GPU memory when the first request is a long prompt

Base: `saguaro/q1-int-144`. Card row: 12-29 on an RX 9070 XT (16 GB, gfx1201, ROCm 7.1), `Inkling-2-Mini-T4-NVFP4-IQ3_XXS` on `saguaro-ik2`, fresh start, first request a 24,417-token prompt: `cudaMalloc` out of memory at `src/ik2/ik2_main.cu:601` a second after `reading the prompt: 24,417 tokens` (`ref/9070xt-oom.log`). 3 of 3. After a short first request the same prompt reads fine.

Four commits on `saguaro/q1-ik2-first-read-oom-144`:

- `bda42d6b5a` — the fix: the prompt read asks its own room at the request's top (`read_room`).
- `2d69bd069a` — the ask sits after the request's busy flag, so a refusal fails the request the request-time way.
- `b39f9f42ad` — the CPU test of the figures (`tests/ik2_plan_test.cpp`).
- `197fb6ea33` — `read_room` prices the rows at the read's real chunk, so a short first read loses no experts.

---

## 1. What the long read allocates, and why a short request first avoids it

### The crash

`dalloc` (`src/ik2/ik2_main.cu:598`) is the one allocator every GPU buffer goes through; its `cudaMalloc` is line `:601`, the crash site. On this path (AMD, FP16 K/V) the only `dalloc` reachable during a prompt read is the **grouped-expert rows** of `rdna_moe()` (`src/ik2/ik2_main.cu:3594`), allocated lazily at `:3611-3612`:

```
R.x16 = dalloc<uint16_t>(R.rows * C), R.h16 = dalloc<uint16_t>(R.rows * F), R.y32 = dalloc<float>(R.rows * C);
R.tiles = dalloc<int>(nt * 4);
```

They are sized `R.rows = S`, the pass's chunk times the picks a token (`K = 8`). At the read's chunk of 2048 that is `2048 x 8 = 16384` rows. Their bytes (`ik2plan::rdna_moe_bytes(16384, 128, 2304, 1024)`) are **260,058,128 (~248 MiB)** — pinned by the test (`tests/ik2_plan_test.cpp:291`). The card had **0.18 GiB free after the load** (`ref/9070xt-oom.log`: `load mem expert cache: 11.44 GiB (free 0.18 of 15.92)`). The rows alone are past that, so the first `dalloc` of the read's first pass returns OOM and the engine `_Exit`s.

### Why the load did not leave room for it

The load books the read's buffers only where the request's positions **grow** the K/V commit. That reservation is `kv_grow`'s ik3 floor (`ik2plan::kv_grow_floor`, called at `src/ik2/ik2_main.cu:870`), and it sits **after** the early return:

```
src/ik2/ik2_main.cu:845:    if (need <= g_kvc.used) return true;
```

A first request that stays inside the committed start step (`kKvStartDefault = 32768`, `src/ik2/ik2_plan.hpp:20`; here `24,417 + max_tokens <= 32,768`) never grows the commit, so `kv_grow` returns at `:845` and the floor at `:870` is never reached — nothing is booked for the read's first-use buffers. The load's expert pools were then sized to the card's **room** (`g_fast_want ? 256 MiB`, `src/ik2/ik2_main.cu:14760`), filling the cache down to 0.18 GiB free, with the read's ~440 MiB of first-use buffers unbooked.

The read's full first-use figure on this card is the floor a grow would keep: `kv_grow_floor(0, rdna, 0) = kKvGrowRoom (64 MiB) + kBlasFallbackSlack (128 MiB) + rdna (248 MiB) = ~440 MiB` (`src/ik2/ik2_plan.hpp:83-87`; test `:294-296`). The room (`:14760`) is 256 MiB — it covers the 192 MiB of slack but not the 248 MiB of rows.

### Why a short first request avoids it

A short first request runs, and at its end the chunks above the conversation go back to the driver: `kv_give_back(kv_live(), serve_maya)` (`src/ik2/ik2_main.cu:17875`; `kv_live` is the high-water of history plus snapshots, with no start-step floor). That returns the start step's committed chunks (~7 x 128 MiB) to the card. The **next** long request therefore has to grow the commit — and the grow reaches `:870`, whose floor books the read's rows and, where the card is short, gives the tier way. So the long read is protected precisely because the short request forced a grow. The first-request-is-long case skips that protection because it never grows.

### Older than 1.4.4 — not brought in by it

`v1.4.3` carries the identical shape; the 1.4.4 diff on this path is hosted-path only. Verified with `git show v1.4.3:src/ik2/ik2_main.cu`:

| site | v1.4.3 | this tree |
|---|---|---|
| `kv_grow` early return | `:809` | `:845` |
| `kv_grow` floor (`kv_grow_floor`) | `:834` | `:870` |
| `rdna_moe` row `dalloc` | `:3403` | `:3611-3612` |
| `rdna_moe` call sites | `:3681`, `:3775` | `:3889`, `:3983` |
| fast-path room (`g_fast_want`) | `:14329` | `:14760` |
| request-end give-back | `:17365` | `:17875` |
| `kKvStartDefault` / `kv_grow_floor` | `ik2_plan.hpp:19` / `:85` | `:20` / `:87` |

The bug is older; 1.4.4 did not bring it in.

---

## 2. The fix at the root

The plan's second branch — **the read borrows room from the pools as the K/V already does** — is what is implemented, at the request's top, before the read's first pass. A new `read_room(Model&, int n_read, std::string& err, bool note)` (`src/ik2/ik2_main.cu:2853`):

1. Gates on the elastic-start layout: a no-op unless `g_kv_vmm` and `dev_cache(0).pools_vmm` (those layouts run exactly as before this).
2. On HIP, reserves `maya::ds4::lt::prepare()` first (idempotent; its own line if refused) so hipBLASLt's workspace is on the card **before** the free figure is read — the same order `kv_grow` uses.
3. Prices the read's rows at the read's **real chunk**: `W_read = even_chunk(n_read, the engine's chunk)` (`src/ik2/ik2_main.cu:2862`), the very cut the read loop makes (`PF1`'s equal chunks, `saguaro/program/prompt_chunks.hpp`), and `work_need = rdna_moe_bytes(W_read * K, E, C, F)` (`:2863`).
4. Computes the floor `kv_grow_floor(0, work_need, kv_lazy_work_have(M))` (`:2867`) — the room, the BLAS slack, the workspace not yet reserved and the rows not yet grown — exactly what a grow would keep.
5. Measures the card (`mem_info`); where free >= floor it returns (no-op on a card with room). Where short it asks the tier via `kv_relief(...)` — the coldest slots to host RAM, the pools' tails back to the driver in whole 64 MiB units, the load's quarter of every pool kept — as the K/V's grow already does. It re-measures and, if still short, returns false with a message: **the request fails with a message, never a crash** (a grow's short does the same).

Called at the two request tops:

- serve: `src/ik2/ik2_main.cu:17231`, **after** `busy = true; g_wd_busy = true;` (`:17221-17222`), so a driver refusal inside it takes the request-time ERR shape rather than `fatal_exit`; a clean short resets `busy/g_wd_busy` like the `ur == 1` path and `continue`s.
- CLI one-shot: `src/ik2/ik2_main.cu:17918`, right after the existing `kv_grow` block, `die(...)` on failure.

### Never experts lost for a chat that does not read long

`read_room` takes `n_read` — `ids.size()` at the serve's top (a resumed conversation's reused base only makes its read shorter, so the figure is the bound), the prompt's at the CLI's — and prices the rows at `even_chunk(n_read, chunk)`, not at `g_work_rows` (the chunk's worst case). The crash row's 24,417-token read still cuts at the 2048 chunk (the 248 MiB of rows, the ~440 MiB floor, the borrow). A short first read prices its own 256-token tile: `even_chunk(100, 2048) == 256` (`tests/ik2_plan_test.cpp:332`), so `256 x 8 = 2048` rows, `rdna_short < rdna / 4` (`:334`) and a floor under the worst case (`:335`) — a 1-unit borrow, not the long read's 4-5 units. `g_work_rows` stays the **grow's** floor figure: a grow protects any chunk read that follows it.

### No smaller chunk

The chunk is untouched. The read runs at its full chunk; only the room for its buffers is arranged.

### Bit-identity

An expert's bytes are the same wherever it sits, so a demoted expert's picks read through the bus to the same answer. The change is a no-op unless the card is short of the read's buffers, and where it acts the answers are unchanged. **No new `SAGUARO_*` switch** (RULES.md item 7): the precedent is ik3's OOM fix `0ff044f33` (1.3.3, same file/class, shipped switch-less). No new env read, so `tools/check_env_ban.py` stays rc 0 (`scratch/check_env_ban-144c.log`: 3205 reads, all in the allowlist) and there is no `config/env_reads_allow.txt` / `docs/SETTINGS.md` obligation.

---

## 3. The same path on CUDA (T4 16 GB, P40) and with FP8 / FP16 K/V — safe, on paper with the figures

**CUDA.** `read_room`'s row term is HIP-only (`#ifdef MAYA_USE_HIP`, `:2858-2865`); on CUDA `work_need = 0`, so the floor is `kv_grow_floor(0, 0, 0) = kKvGrowRoom + kBlasFallbackSlack = 192 MiB` (`src/ik2/ik2_plan.hpp:83-87`; test `:263`, `:322`). That 192 MiB stands inside the fast-path room of 256 MiB (`:14760`) even where the pools fill the card down to it (test `:322`). There are no AMD grouped rows on CUDA, so the ~248 MiB term that broke the 16 GB AMD row does not exist there; the T4 and P40 read's first use is the BLAS slack, which the room books. **Safe.**

**FP8 / FP16 K/V.** The read's most has **no K/V dtype term** — the rows are the pass's tokens x picks whatever the rows' dtype (`rdna == rdna_moe_bytes(rows, 128, 2304, 1024)` regardless; test `:326`). The FP8 rows' own FP16 copies (`2 x 32768 positions x KD 1024 x 2 B = 128 MiB`, test `:327`) are the **load's** work buffers (`kv_k16` / `kv_v16`, `src/ik2/ik2_main.cu:3365-3366`), booked at the load, not the read's first use. So FP8 and FP16 K/V leave the read's figure unchanged. **Safe.**

**The 24 GB card (P40), derived.** Every expert fits at the load — the full cache (11.57 GiB, the one-T4 quant's experts whole) beside a 4.00 GiB ceiling's K/V and the load's state, ~17.5 GiB free beside the cache. The plan's inequality `read_most + pools + K/V floor <= free room` holds with GiBs to spare (`17.5 GiB` free vs `~0.44 + 11.57 + 0.19` GiB; test `:317-319`), and **no borrow is asked** — `read_room` returns at step 5 on a card with room. **Safe.**

**The 16 GB card (RX 9070 XT), the crash row.** The booking breaks the inequality: `read_most (~0.44 GiB) + pools (11.44 GiB) + K/V floor (0.19 GiB) > free room (11.62 GiB)` (test `:302-303`), and the free after the cache (0.18 GiB) is below the read's most alone (test `:304`). This is the crash. `read_room`'s borrow restores it: it asks the tier for `read_most - (free_room - pools) = ~255 MiB` (test `:307-308`), and the tier's reach over the pools' tails (`pool_mapped(1, pools, 64 MiB) - pool_mapped(1, pools/4, 64 MiB)`) covers the borrow plus the K/V floor's share (test `:310-311`). After the borrow the rows fit the floor beside the slack and the room (test `:313`).

---

## 4. The CPU test of the figures

`tests/ik2_plan_test.cpp`, new section `ik2-first-read-oom-144` (`:278-336`), pins the plan's inequality at both cards and the fix's arithmetic, all from the row's and the model's own figures (a 2048 chunk's rows: `2048 x 8` picks, `E 128`, `C 2304`, `F 1024`; the 24 GB arm derived as `REPORT-ik2-room-144` derives the P40's, no pack header read):

- the grouped rows' bytes at the read's real chunk: `260,058,128` (`:288-291`);
- the read's most: `192 MiB + rdna`, `~440 MiB` (`:294-296`);
- **16 GB**: `read_most + pools + K/V floor > free room` (the crash, `:302-303`); the free after the cache below the read's most alone (`:304`); the borrow the read asks, a few hundred MiB (`:307-308`); the tier's reach over the borrow plus the K/V floor (`:310-311`); the rows fit the floor beside the slack and the room (`:313`);
- **24 GB**: `read_most + pools + K/V floor <= free room`, GiBs to spare, no borrow (`:317-319`);
- the CUDA floor `192 MiB <= 256 MiB` room (`:322`);
- FP8 / FP16: the rows carry no K/V dtype term (`:326`), the FP8 rows' FP16 copies `128 MiB` booked at the load (`:327`);
- the real-chunk pricing: `even_chunk(24417, 2048) == 2048` (`:331`), `even_chunk(100, 2048) == 256` (`:332`), the short rows a fraction of the worst case and their floor under it (`:334-335`).

Run standalone (the plan's CPU test):

```
g++ -std=c++17 -Wall -Wextra -O1 tests/ik2_plan_test.cpp -o scratch/ik2_plan_test && ./scratch/ik2_plan_test
```

Result: `ik2_plan_test: ok`, rc 0, zero warnings.

---

## 5. Verification run (CPU + CUDA build + HIP syntax only — the manager runs the cards)

- **CUDA build** (`saguaro-ik2`, `ik2_engine`; nvcc 13.1, sm_75, `-j 6`, `nice -n 10`): rc 0, zero errors, the warning set unchanged from the pre-change build. `scratch/cuda-build-144c.log`; objects newer than source, binaries linked.
- **HIP syntax** (`-fsyntax-only`, gfx1201) over the database's two `src/ik2/ik2_main.cu` entries (the tool's one-time configure, not the 668-file sweep): both rc 0. `scratch/hip-changed-144c.log`.
- **CPU test**: `ik2_plan_test: ok`, rc 0 (above).
- **env-ban**: `tools/check_env_ban.py` rc 0, `scratch/check_env_ban-144c.log`.

No GPU was touched: no CUDA/HIP test binary, no engine run, no `nvidia-smi`.

---

## 6. Disclosures

- **No new switch.** The fix ships switch-less (RULES.md item 7; ik3 precedent `0ff044f33`). It is a no-op unless the card is short of the read's buffers, and where it acts the answers are bit-identical (an expert's bytes are the same wherever it sits).
- **Resumed-conversation nuance.** `read_room` prices the rows at `even_chunk(ids.size(), chunk)`. A resumed conversation's reused base makes its *read* shorter than `ids.size()`, so `ids.size()` is an upper bound — the borrow is never smaller than the read needs, and never larger than the chunk's worst case. This is the safe direction (over-provision, never under).
- **The 24 GB / CUDA / FP8 arms are on paper.** Their figures are derived from the model's and the row's own constants and the `REPORT-ik2-room-144` P40 derivation, not read from a pack header; the card commands below are for the manager to confirm on the real cards.

---

## 7. The exact card commands (for the manager)

The card row is the RX 9070 XT (16 GB, gfx1201, ROCm 7.1) running `Inkling-2-Mini-T4-NVFP4-IQ3_XXS` on `saguaro-ik2`. Reproduce the crash row, then confirm the fix. Build on the card with the card's own HIP toolchain (the manager's ROCm 7.1 build of this branch), then:

**A. Reproduce / confirm the fix — first request is the long prompt, fresh start.** Start the server the way the card row starts it (the same `./saguaro.sh --config <the card's HIP config>` the row used; the row's server answered on `127.0.0.1:8094`, model alias `ling` -> `Inkling-2-Mini-T4-NVFP4-IQ3_XXS`). With a fresh load (no request yet), send one request whose prompt is ~24,417 tokens and whose `max_tokens` keeps `prompt + max_tokens <= 32768` (so the first request stays inside the committed start step — the exact crash condition), e.g.:

The prompt content is the card row's own (~24,417 tokens once tokenised) — reuse the corpus that row sent, or any text the engine's tokenizer counts to ~24,417 tokens; the exact bytes do not matter, only the token count and that `prompt + max_tokens <= 32768`. Send it as the first request after a fresh load:

```
python3 - <<'PY'
import json, urllib.request
prompt = "<the card row's ~24,417-token prompt>"   # the manager fills this from the row's corpus
body = json.dumps({"model": "ling", "messages": [{"role": "user", "content": prompt}], "max_tokens": 256}).encode()
req = urllib.request.Request("http://127.0.0.1:8094/v1/chat/completions", data=body,
                             headers={"Content-Type": "application/json"})
print(urllib.request.urlopen(req).read().decode()[:400])
PY
```

**Expect with the fix:** the read completes. The engine log shows `reading the prompt: 24,417 tokens` followed by a `NOTE kv:` line (the expert tier gave way: N experts moved to host RAM, X GiB returned to the card) instead of `cudaMalloc ... out of memory (src/ik2/ik2_main.cu:601)`. The answer is correct (a demoted expert reads through the bus to the same pick).

**Expect without the fix (the crash row):** `saguaro ik2: cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T)): out of memory (src/ik2/ik2_main.cu:601)` then `the GPU ran out of memory during this request`.

**B. Regression — short first request, then the long one.** Fresh start; send a short request first (e.g. `"hi"`, `max_tokens 8`), then the ~24,417-token request as in A. **Expect:** both complete; the long read now grows the commit (the short request's give-back returned the start step's chunks), so the grow's floor protects it — the same path as before the fix, unchanged.

**C. No-borrow control — a card with room.** On the P40 (24 GB) or any card where the load leaves >= ~0.44 GiB free beside the cache, send the ~24,417-token request as in A. **Expect:** the read completes with **no** `NOTE kv:` line and **no** experts demoted — `read_room` returns at step 5 (the card has room), the answers bit-identical to a pre-fix run on that card.

**D. CUDA arms (T4 16 GB, P40).** On each, with the card's CUDA build of this branch, send the ~24,417-token request as in A. **Expect:** the read completes; on CUDA `work_need = 0`, the floor is 192 MiB inside the 256 MiB room, so no borrow is asked and the answers are unchanged.

### GPU tests owed (the manager runs the cards)

1. The RX 9070 XT reproduction (A) — the crash row's exact condition, now expected to read with a `NOTE kv:` give-way instead of the `cudaMalloc` at `:601`.
2. The short-then-long regression (B).
3. The no-borrow control on a 24 GB card (C).
4. The CUDA T4 and P40 runs (D).
5. The FP8 / FP16 K/V arms, if a card row exercises them (the figures say the read's most is unchanged by K/V dtype; confirm on a card that runs FP8 K/V).