# REPORT-port-cgroup-free-mem

Free RAM must respect cgroup limits (Basalt PR 1670 / 8a16349bb + f61c39009, MIT). Every RAM reading a decision is
sized from now takes min(MemAvailable, the room under this process's cgroup limits - v2 `memory.max -
memory.current`, the v1 equivalent) inside a container or a systemd slice with a limit: the class of 1.3.5's start
OOM ("the box has 128 GB free, the container has an 8 GB limit"). One helper per language, tests with fake cgroup
files, CHANGELOG one line under 1.3.6, credit in NOTICE.md and every commit body. CPU tests and compile checks
only - no GPU touched.

Base: 39e2655b4f (dev, 1.3.6-dev) on saguaro/q1-port-cgroup-free-mem. Five commits:

| commit | step |
|---|---|
| 4866e33345 | 1 - the one C++ helper + its 34-check test |
| f08ae9c595 | 2 - the src/ engines' readers rewired onto it |
| ba75746deb | 3 - ds4's ram_avail + its fixture test rewritten |
| cfa5d1a98c | 4 - the Python helper + saguaro.py's mem_gb wired + its test |
| ed7b610abf | 5 - NOTICE.md credit + the CHANGELOG line |

## The audit (the plan's list)

- **engines/qfn host_available_memory - already cgroup-aware, untouched.** `detail::host_available_memory`
  (engines/qfn/src/core/expert_source.cpp:383) reads MemAvailable under the cgroup limits, fail-closed
  (`sample_host_memory`); `available_host_bytes` (engines/qfn/src/core/conversation_memory.cpp:372) the same for
  the conversation memory.
- **ple auto - already capped, untouched.** generate.cpp:7187's `pf.available = std::min(hm.available, hm.commit)`
  takes the same reading.
- **the RAM-pressure ladder - already on it, untouched.** host_pressure.hpp:13-14/:40 and generate.cpp:14958 read
  `host_available_memory` ("MemAvailable under the cgroup limits - detail::host_available_memory, the reader the
  resident tier itself is sized by").
- **saguaro.py mem_gb - was not; wired (step 4).** `_mem_gb_real` (saguaro.py:1129) read MemAvailable + the ZFS ARC
  with no cgroup figure; it now caps the available figure through `tools/host_mem.py`. The total stays MemTotal.
- **the src/ engines' RAM plans - were v2-only, top-group-only, or unbounded; rewired (steps 1-3).**

## What changed

### Step 1 - the one C++ helper (4866e33345)

`include/maya/platform/host_ram.hpp`: `RamProbePaths` (the fixture seam: meminfo, self_cgroup, cgroup_root),
`cgroup_headroom_bytes(paths, credit_file_cache)` - the smallest saturating (limit - usage) over this group and
each ancestor under the mount, v2 with the optional file-cache credit (memory.stat's `file` less its dirty and
writeback pages, never more than `memory.current`), v1 (`memory.limit_in_bytes - memory.usage_in_bytes`, the
near-2^62 unlimited skipped, no credit), a v2 line winning a hybrid mount; `ram_under_cgroup_limits(host, ...)` and
`host_ram_available_bytes(...)` over it; `meminfo_available_bytes` / `meminfo_total_bytes`. nullopt = no finite
limit visible (the host figure stands); an unparsable file is skipped, not fatal; a `..` escape is refused; usage
over the limit is a known zero. `tests/host_ram_test.cpp`: 34 checks on fixture directories, registered beside
`give_back_policy_test` in CMakeLists.txt.

### Step 2 - the src/ readers rewired (f08ae9c595)

- `src/core/glm_fast_path.cu`: `avail_ram_now()` (:851) caps MemAvailable + the reclaimable ARC; its callers
  (:1627, :2217, :2514) and the unified-memory pool site (:1686, which had its own inline meminfo read) now size
  from it; the layer-split site's `avail_kb` is capped in place (:2202). The log strings are unchanged.
- `src/core/glm_prefill.cu`: `avail_ram_bytes()` (:75) caps the same way.
- `src/ik2/ik2_main.cu`: `host_ram_avail()` (:808), `hot_mem_avail()` (:11205, the cap at :11218 - the hot tier's
  `ram_left` and `pin_ram_check` both read it) and the APU/UMA block (:12290) capped.
- `src/hy4/hy4_lane.cpp`: `ram_available()` (:578) capped - hy4_model.cu and ling size their lanes from it.
- `src/mm3/mm3_os.hpp`: `ram_avail()` (:44) - its inline v2 walk replaced by the helper (v1 and the ancestor walk
  come with it); the "room wins when MemAvailable is absent" semantics kept.
- `src/core/expert_source.cpp`: `available_memory_bytes()` (:174) - its v2-only walk and `memory.stat` reader
  replaced by the helper with the credit on; the now-dead file-local `read_cgroup_memory_stat` removed. The public
  `detail::CgroupMemoryStat` / `detail::cgroup_available_bytes` stay (header API; `file_expert_source_test` pins
  them).
- `include/maya/platform/give_back.hpp`: `read_now()` (:84) - the mount's top group, v2 only, becomes the full
  v1+v2 ancestor walk; its semantics kept (the room applies even when MemAvailable is missing). The pure
  `cgroup_room` / `mem_available` stay - `give_back_policy_test` still pins them and passes.

### Step 3 - ds4 (ba75746deb)

`src/ds4/ds4_model.cu`'s `ram_avail` (:309, declared :139) takes the helper's `RamProbePaths` with a default -
every caller unchanged - and its inline v2 walk becomes `cgroup_headroom_bytes(paths, credit)` with the file-cache
credit its `memory.stat` walk always gave; it gains the v1 tree and the hybrid preference, and an unknown host
figure is still capped by a known room. `tools/test_ds4_ram_avail.py` rewritten: the extracted-helper fixture's
cgroup files become real files under a fixture root (the helper reads them with `std::ifstream`, not the
`read_file` map), 4 new checks - v1 limit, v1 exhausted, the v1 sentinel, a v2 line beating a tighter v1 - 23
total, all passing.

### Step 4 - the Python helper (cfa5d1a98c)

`tools/host_mem.py` mirrors the C++ rules (the same walk, the same credit, the same fail-open, the same escape
guard, `None` where no finite limit is visible; Linux only). `saguaro.py`'s `_mem_gb_real` caps its available
figure through it: MemAvailable plus the reclaimable ARC comes down to the room, the total stays the machine's,
and a host without limits reads exactly what it read before (the Windows and macOS branches are untouched).
`tools/test_host_mem.py`: 22 checks - meminfo parsing, the v2 walk's tightest-ancestor and known-zero rules, the
credit's clamps, v1's sentinel and walk, v2 over v1, the container's root group, the escape refused - and
`saguaro._mem_gb_real` wired through them with the meminfo and the room faked.

### Step 5 - the credit (ed7b610abf)

NOTICE.md: the Basalt PR 1670 attribution (https://github.com/jesdga95/basalt, MIT License, Copyright (c) 2026
Jesus Gulfo, commits 8a16349bb + f61c39009) - no Basalt code is copied; engines/qfn's
`strata::core::host_available_memory`, already in this tree, was the reference. CHANGELOG: the one line under
1.3.6.

## Semantics decisions (disclosed)

- **Only the free figure is capped, never MemTotal** - saguaro.py's total, hy4's `ram_total`, ik2's
  `hot_mem_avail` total stay the machine's (the plan's formula is about what may be *used*).
- **expert_source.cpp's credit converges**: its old reading credited `inactive_file` (its `memory.stat` reader never
  read `file`); the helper credits `file` less dirty and writeback - the ds4 form. Inside a container with a
  large file cache this is slightly more credit (slightly less conservative); the kernel reclaims file cache at
  the limit before it kills anything, which is the credit's whole justification. Its unreadable-cgroup
  fail-closed becomes the tree's fail-open (one broken file must not turn a start into an "unknown RAM"
  fallback); engines/qfn's fail-closed `sample_host_memory` stays that tree's rule.
- **Fail-open everywhere in the src/ tree**: an unparsable limit file is skipped, not fatal - the tree's readers
  have always skipped what they cannot read.
- **ds4's `cfg.ram_avail`** (ds4_store.hpp:84, set at ds4_model.cu:9593 to `ram_room`) is a different figure -
  untouched.
- **The glm log strings are verbatim** (verified: no test, serve or tool parses them); the unified-pool line now
  prints the capped figure under the "MemAvailable" label - on a host without limits the number is the same.

## Tests run (CPU only, one at a time)

- `tests/host_ram_test.cpp`: `c++ -std=c++20 -Wall -Wextra -Werror -I include` - **34 checks passed**.
- `tests/give_back_policy_test.cpp`: compiled and run - **OK** (the pure functions untouched; `read_now`'s new
  include compiles clean).
- `/opt/llm/saguaro/.venv/bin/python -m unittest tools.test_ds4_ram_avail` - **OK, 23 fixture checks passed**.
- `/opt/llm/saguaro/.venv/bin/python -m unittest tools.test_host_mem` - **OK, 22 tests**.
- Compile checks (no nvcc/hipcc on this machine): `mm3_os.hpp` and `give_back.hpp` + `host_ram.hpp` through
  scratch probes (`c++ -std=c++20 -Wall -Wextra -Werror -fsyntax-only`), expert_source.cpp's new call pattern
  through a scratch probe. **The .cu edits (glm_fast_path.cu, glm_prefill.cu, ik2_main.cu, ds4_model.cu,
  expert_source.cpp) are reviewed, not compiled.**

## GPU list for the manager

- Builds: maya_engine (glm_fast_path.cu, glm_prefill.cu, expert_source.cpp), maya-ds4, maya-mm3, maya-hy4,
  maya-ik2 - the .cu edits are uncompiled here; `host_ram_test` and `give_back_policy_test` are registered CPU
  tests (ctest), `file_expert_source_test` links maya_engine and pins the untouched `detail::cgroup_available_bytes`.
- Card runs: the 1.3.5 OOM class repro - inside a container with a memory limit below MemAvailable, start GLM,
  DS4, IK2, MM3 and Hy4 and confirm the plans size from the room (glm fast's unified-memory line names the
  figure), and `saguaro.py`'s memory question reports the capped available.

## Out of scope (disclosed)

- `serve/telemetry.py` - telemetry, not a decision.
- `serve/server.py`'s `amd_gpu_free_bytes` - the APU's GPU-free estimate (its MemAvailable read stands the GTT
  carve-out estimate); a follow-up candidate, pinned by serve/test_server.py:2875-2898.
- `setup.py`'s `ram_gb()` - MemTotal for the installer's display, not a free-RAM decision.
- `src/program/generate.cpp`'s `mem_sample()` - diagnostics (the stall report) only.
- `tools/qfn_fit.py`'s MemAvailable mentions are comments about the engine's own figure.

## Open questions

- Whether expert_source.cpp's credit should be re-unified with engines/qfn's expert_source variant (which still
  subtracts a low-watermark `min(credit/2, limit/64)`): two trees, two documented forms, both converge on the
  helper's rules here.
- The CHANGELOG carries two "### Saguaro 1.3.6 (unreleased)" headings (a pre-existing artifact); the new line went
  under the first, the empty duplicate is untouched.
- `host_ram_test`'s CMake registration is not exercised by a full configure here (no GPU toolchain); it was
  compiled and run directly with g++ instead.

Boundary: everything under this worktree; scratch/ (gitignored) holds the compile probes; no GPU, no engine run,
no network; the plan's engines/qfn items were verified by reading, not changed.