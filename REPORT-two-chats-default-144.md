# REPORT-two-chats-default-144

A stock install answers two chats at once, on every family of the model host (`saguaro-model`).

Base: `saguaro/q1-int-144` (`903c2b62df`). `ref/RULES.md` binds. CPU + Python + CUDA build only - **no card ran
anything here**; the card runs are the manager's, listed at the end. `src/ling` and `models/ling/ling_spec.hpp`
were not edited (ling-step-144 / ling-plan-figures-144 own them); what Ling would need there is named below.

## The seen problem, and its root

Seen 12-28 (RX 9070 XT and Tesla P40, `ref/ling-9070xt.log` line 4): a Ling config without `--parallel` starts
with `1 rows`, so a second chat waits for the first answer to end. Inkling, with the same kind of config, answers
two at once.

The root is not the C++ host's default - `Args::parallel` is already `2` (`app/model_host/host_main.cpp:105`). It
is that **every port forces `--parallel 1` when nothing names a number**, so the host's `2` is unreachable through
the server, and the host had **no fallback**: given two conversations it plans `g = parallel` full-context
guarantees and, when they do not fit, refuses the load by name (`host_main.cpp`'s `the cards do not hold the model`)
instead of dropping to one. Inkling answered two only because its config carried a number (the Models page's
"Answers at once", `serve/families/ik2.py`'s `cfg.get("parallel")`); a config without one started at one row, like
Ling's.

## 1. The table: what each family's stock setup writes, what the port and host take when it is missing, and what the plan does when two do not fit

`setup` = `saguaro.py`'s stock writer for the family. `port (before -> after)` = what `serve/families/<fam>.py`
(the Qwen path is `serve/qfn_host.py`) hands the host when the config names no number. `host` = the rows `saguaro-model`
starts with. `two do not fit` = the plan's verdict at two full-context conversations.

| family | stock setup writes for `--parallel` | port (before -> after) | host (before -> after) | two chats do not fit at the full context |
|---|---|---|---|---|
| **qfn** | several GPUs: `"parallel": 2` (`saguaro.py:14467,14555`); one GPU: nothing (`par` is 1, not written) | `--batch`/`--slots`/`cfg["parallel"]` else **1** -> **key omitted** (`qfn_host.py:287`) | 1 row -> **default: 2 where room, else 1** | **shares_context** (`models/qfn/qfn_spec.hpp:304`): the reduction loop (`host_main.cpp:608`) lowers the guarantee `g` to what fits beside every expert in RAM, the rows stay 2, the rest park and grow - two chats still answer. This is the elastic the plan says to quote. |
| **ik2** | nothing (`--parallel` is not a setup flag, `saguaro.py:2896-2902`; the Models page or the config's own `--parallel` sets it) | `--parallel`/`cfg["parallel"]` else **1** -> **key omitted** (`ik2.py:273`) | 1 row -> **default: 2 where room, else 1** | no `shares_context`: `g = 2`; a config value that does not fit is refused by name (the setup's `--plan` check re-asks); the host **default** drops to **1** with the start line. Inkling's engine answers up to 8 where one GPU holds every expert (`families/ik2.py:35`). |
| **ling** | `--parallel N` only where `ling_parallel`/`max_parallel` finds room for N > 1 (`saguaro.py:17825-17829`, `families/ling.py:354`); nothing for one | `--parallel` else **1** -> **key omitted** (`ling.py:237,391`) | 1 row -> **default: 2 where room, else 1** | no `shares_context` (it would live in `models/ling/ling_spec.hpp` - **forbidden here**): a config value that does not fit is refused (setup `--plan` re-asks); the host **default** drops to **1** with the start line. See "What Ling would need" below. |
| **glm** | nothing (the generic `write_config` writes `--parallel` only when given, `saguaro.py:8262`) | `base()` `--parallel` else **1** -> **key omitted** (`host_port.py:221`) | 1 row -> **default: 2 where room, else 1** | no `shares_context`: as ik2 (config value refused / default drops to 1). |
| **ds4** | `--parallel N` where `ds4_parallel_default` finds N > 1 (several GPUs, capped at `DS4_PAR_MAX = 4`); nothing for one (`saguaro.py:12193-12200`) | `base()` else **1** -> **key omitted** | 1 row -> **default: 2 where room, else 1** | no `shares_context`: as ik2. |
| **hy4** | nothing (`--parallel` is not a setup flag; `families/hy4.py:6` "one conversation at a time") | `base()` else **1** -> **key omitted** | 1 row -> **default: 2 where room, else 1** | no `shares_context`: as ik2. The "one at a time" is the old engine's and the setup menu's, not the host's: the host's `HostLoop` admits rows for any family (`runtime/sched/.../host_loop.hpp`, SCHED-1 "no solo path"), and hy4-joined-144 added a joined multi-row pass behind `SAGUARO_HY4_HOST_JOIN`. |
| **mm3** | nothing unless given (`saguaro.py:13163-13164`) | `base()` else **1** -> **key omitted** | 1 row -> **default: 2 where room, else 1** | no `shares_context`: as ik2. |
| **glimmer** | `"parallel": 2` (`saguaro.py:18650`, non-Metal; a Mac is one conversation) | no port - the config's own `"parallel"` key is the host's | **2** (config value wins; `parallel_given`) | config value: refused by name if two do not fit (the setup's `--plan` check re-asks before the config is kept). No `shares_context`. |
| **nemochonk** | `"parallel": 2` (`saguaro.py:18561`) | no port - the config's own `"parallel"` key | **2** (config value wins) | as glimmer. |

The host's row placement is generic - `HostLoop` admits every free row and runs one decode step a lane over the
decoding rows for any family (`runtime/sched/include/saguaro/sched/host_loop.hpp:5-12`; `Step::rows` is a step's
conversations, `include/saguaro/model/model.hpp:238-240`). The `PARALLEL` descriptors' `supported: False` for
hy4/ik2/ernie is the old engine's shape and the setup menu's, not a host row cap - ik2's own row says its engine
"answers up to 8". So the host default reaches all nine families; the manager's card runs are what prove each.

## 2. The changes

### 2a. The host's default becomes two where the plan has room, else one - ONE start line (`app/model_host/host_main.cpp`)

- `Args::parallel_given` (`host_main.cpp:106`), set by `--parallel` (`:195`) and by the settings file's `"parallel"`
  (`:319`). **A config value always wins**: the default block runs only when neither named a number.
- The default block (`host_main.cpp:1014-1050`), before the `... N rows ...` start line so that line prints the
  resolved number: it trial-plans at two conversations on copies (`fit_plan`, the same call the load makes), and
  - **room** (the plan valid and the expert cache at its floor - `HostPlan::ok()`; for a family that places nothing,
    the pooled plan valid): keeps **2**, adopts what the trial settled into the config, and prints ONE line -
    `[host] 2 chats by default: the plan has room for 2 at the full context; a config's own --parallel always wins`;
  - **no room**: sets `parallel = 1` and prints ONE line - `[host] 1 chat by default: two at the full context do not
    fit (<the plan's own refusal>); a config's own --parallel always wins` - and the load runs once more at one
    conversation from the same facts;
  - the set cannot carry the family at all (`p.why`): nothing is decided here; the load refuses by name below, as before.
- `info["multi"] = a.parallel` (`host_main.cpp:1433`) is what the server reads as its conversations-at-once
  (`serve/model_host.py:384`), so the server's queue follows the host's resolved rows.

### 2b. The ports stop forcing `1` (`serve/families/host_port.py`, `ik2.py`, `ling.py`, `serve/qfn_host.py`)

When neither the args nor the config's own `"parallel"` named a number, the port now **leaves the key out** of the
host config, so `serve/model_host.py`'s `host_args` omits `--parallel` and the host's default decides. A config's
own value - the args' `--parallel`/`--batch`/`--slots`, or the config's `"parallel"` key - is passed through unchanged
and always wins. (`host_port.py:221` `base()` covers glm/ds4/hy4/mm3; `ik2.py:273`, `ling.py:237,391`,
`qfn_host.py:287` are the families with their own reading.)

### 2c. A lone chat does not lose speed or experts - the memory is taken when it arrives (elastic; how QFN does it)

The room for the second chat is not booked as a second full context at the load. Three pieces, all QFN's:

1. **Book as used.** The load sizes the conversations' state at the Store's first size, not the full context
   (`host_plan.hpp`'s `load_state_bytes(spec, devices, rows, cells0)` with `cells0 = min(ctx, 4096)`,
   `host_main.cpp`'s `at()` lambda): a second conversation's initial state is a few thousand cells - small beside the
   expert pool - and its full-context K/V is written by the Store as the chat grows.
2. **The expert cache gives way as the chats grow** (`host_plan.hpp`'s `CardBudget::make_room`/`quiet`, the host's
   give-way): the cache is sized past the conversations' state at load and gives down to its floor as they grow, and
   takes back at a quiet point. The room check in 2a keeps the cache at or above its floor even with both at the full
   context, so a lone chat never finds the experts below the floor for a second chat that is not there.
3. **QFN lowers the guarantee, not the rows** (`Caps::shares_context`, `include/saguaro/model/model.hpp:94-96`;
   `host_main.cpp:608-618`): where the machine does not hold every conversation at the full context, the plan
   guarantees as many as fit beside every expert in RAM and the rows past those park and grow. QFN is the only family
   that sets `shares_context`, so it is the only one that can answer two where two *full contexts* do not fit.

### 2d. Setup: no change needed, and the menu TEXTS are untouched (step 4)

No stock setup writes an explicit `--parallel 1` that would pin out the host default: ds4, ling, qfn and mm3 write a
number only where it is greater than one (`saguaro.py:12197,17828,14555,13164`), glm/hy4/ik2 write nothing unless
given, and glimmer/nemochonk already write `2` (a config value, which wins). `saguaro.py` was **not edited** - the
setup menu's TEXTS are exactly as they were (Ken's hold point); only the host and the ports changed.

## 3. `docs/design/LING-ON-HOST.md` section 3 item 5 - corrected

Item 5 said "A step runs its rows one after another (as `--parallel` does today): N chats share one chat's speed."
After **ling-batch-144** that is still true **by default** but no longer the only mode:

- step 1 (`4a8fc54642`) gave the engine `host_bind_rows` / `step_rows`: a step's R rows x W cells in ONE forward,
  every row's attention on its own state, every layer's expert work grouped over all the rows' tokens (R == 1 the
  single-row path at full speed);
- step 2 (`ecee94df99`) batched the step's rows' drafts through one engine call (`mtp_draft_rows`);
- the family runs them behind `SAGUARO_LING_SHARED_STEP` (`models/ling/ling_spec.hpp:55`, **OFF until measured**:
  unset or 0 the rows run one after another as before, and it only engages above `--parallel` 1), and a step that
  cannot share - a turning row, rows at another rope level, a fresh row at pos 0 - runs a row at a time.

Item 5 is rewritten to say so, and section 4's unit 6 ("One forward for several rows; reads beside answers") - the
unit ling-batch-144 is - is marked `(done, not run on a card; behind SAGUARO_LING_SHARED_STEP, off until measured)`,
matching the other units. Unit 6's "Done when" (2 and 4 chats faster than taking turns) is the card measure that
turns the switch on.

## 4. Tests

- **`serve/test_two_chats_default.py`** (new, 7 tests, all OK): for every port - glm, ds4, hy4, mm3, ik2, ling, qfn -
  the **server's default** (a config naming no number leaves the key out and `host_args` omits `--parallel`) and a
  **config's own value** (the args' flag or the config's `"parallel"` key is passed through and wins).
- **Five port tests updated** to the new default contract (`test_ling_host.py`, `test_ik2_host.py`, `test_glm_host.py`,
  `test_ds4_host.py`, `test_hy4_host.py`): the production shape (no `--parallel`) now asserts the key is left out
  instead of `--parallel 1`; the explicit-value tests are unchanged. All OK (ling 41, ik2 12, glm 24, ds4 22, hy4 20).
- **`app/model_host/tests/host_place_test.cpp`'s `two_chats_default_cases`** (new): the **plan's choice per family
  from the fixed figures** - a 24 GB card with 32 GB RAM and a 16 GB card with 96 GB RAM - over the host's own verdict
  (`card_demand` -> `mem::plan` -> `cache_fit` -> the experts' RAM grant, valid and the cache at its floor). Glimmer
  and NemoChonk (the two families with a CPU fixture pack) choose **2** on both machines; a 4 GB card at a 4194304
  context - one chat fits, two do not - chooses **1** (the fallback). Passes.
- The rest of the suite still green: `test_qfn_host` (19), `test_mm3_host` (20), `test_families` (1),
  `test_model_host` (72); C++ `host_devices_test`, `expert_ram_test` (187 checks), `host_loop_test` all pass with the
  host change in.

The other seven families' plan choice from the fixed figures is not asserted on CPU - they have no fixture pack to
describe from - so the table's mechanism and the manager's card runs carry them.

## 5. Builds

- **CPU**: `saguaro_host` (which carries `host_main.cpp`) and the host tests build clean; `host_main.cpp` recompiled
  alone, rc 0, no new warnings. `host_place_test`, `host_devices_test`, `expert_ram_test`, `host_loop_test` run.
- **HIP / CUDA**: no `.cu` or HIP/CUDA-specific file changed. `host_main.cpp` and `host_place_test.cpp` are portable
  app-level C++ (argument parsing, the planner call, `fprintf`) with no `__HIP__`/CUDA construct; they compile clean
  under the CPU build's flags, which are the same language the HIP and CUDA builds give a `.cpp`. Said, not deferred -
  the 668-file HIP sweep and the GPU linkage are the integration's and the manager's, as every prior CPU-only branch's
  report leaves them.

## 6. Card commands for the manager

No card ran here. On a card (one T4 / P40 first, then the RX 9070 XT for Ling), with `saguaro-model` built with the
family:

1. **The default line and the rows.** Start the host on a stock config that names no `--parallel`:
   `./build/saguaro-model --serve --family <fam> --pack <gguf> --devices 0`. The start carries ONE of
   `[host] 2 chats by default: the plan has room for 2 at the full context; ...` or
   `[host] 1 chat by default: two at the full context do not fit (...); ...`, and the `... N rows ...` line matches it.
2. **Two chats at once.** With the server up (`SAGUARO_<FAM>_HOST=1 ./saguaro.sh`), send two fixed greedy requests
   together: both answers come back whole, and the server's `N conversations at once (--parallel)` line
   (`serve/server.py:13727`) reads 2 where the host chose 2.
3. **A config value wins.** Re-run with `"parallel": 1` (or `--parallel 1`) in the config: the default line is gone
   and the host starts at 1 row.
4. **A lone chat keeps its experts.** With the default at 2, decode one chat: no `could not be read` line, and the
   expert cache's load line is not below the floor the one-chat plan gave (the give-way log stays quiet until a second
   chat grows).
5. **QFN's elastic two.** On a card where two QFN full contexts do not fit: the load still says 2 rows, the plan line
   reports the lowered guarantee (`N of M conversations fit at the full context together; past that the ones at rest
   park`, `host_main.cpp:1120`), and both chats answer.
6. **Ling on the 9070 XT / P40** (the seen machine): a stock Ling config without `--parallel` now starts at 2 rows
   where the plan has room for two at the configured context, else 1 with the line saying why.

## 7. Known gaps, stated honestly

- **Ling cannot lower its guarantee here.** QFN answers two where two *full contexts* do not fit because it sets
  `shares_context`; Ling does not, and the flag lives in `models/ling/ling_spec.hpp`, which this plan forbids editing.
  So Ling gets two only where two full contexts fit outright, else one with the line. **What Ling would need** (named,
  not done): `models/ling/ling_spec.hpp` to set `c.shares_context = true` for the host path - the same seam QFN sets
  at `models/qfn/qfn_spec.hpp:304` - so `host_main.cpp:608`'s reduction lowers Ling's guarantee beside the expert
  pool and its rows park and grow as QFN's do. That is an engine-semantic change only a card verifies.
- **The C++ per-family choice is asserted for glimmer and nemochonk only** (the fixture-pack families); the other
  seven are the table's mechanism plus the manager's card runs.
- **The default block trial-places the plan twice** at a start with no configured number (once to decide, once to
  load). It is pure arithmetic over the family's placement - no allocation, no device - so the cost is negligible at a
  start, and the decided number is adopted so the load's plan is the trial's.
- **QFN's one-card measurement is revisited.** The setup keeps one-card QFN at parallel 1 because "parallel decoding
  lost speed there" on the 16 GB AMD card it was measured on (`saguaro.py:14463-14466`) - that was the old engine.
  The host default now gives one-card QFN two where the plan has room; card command 5 is what settles whether the
  host's two is faster than its one on that card.
- **No switch gates the new default.** It is the host's default, unconditional, like the host's own planning rules
  (`ref/RULES.md:7`); a config's value is the override, and the ONE start line says which of the two the host chose
  and why. If the manager wants it behind a switch until measured, that is a one-line change to gate the block.
- **`--plan` reports the plan at the requested parallel, without the room-check fallback** (the fallback is in the
  `serve` path; `--plan`/`--describe` return at `host_main.cpp:942`, before the block). This does not diverge from the
  load in the real setup flow: the only families that run the setup's `--plan` check against the C++ host are
  nemochonk and glimmer, and their configs **always** carry an explicit `"parallel"` (`tools/nemochonk/setup.py:343`,
  `tools/glimmer/setup.py:299`, both `int(parallel)` default 2), so `parallel_given` is true and the block never fires
  for them - `--plan` and the load agree. qfn's plan check (`saguaro.py:14909`) runs `qfn_exe()`, a separate engine, so
  this change does not touch it; the ported families run no setup plan check and go straight to `serve`, where the block
  resolves 2-or-1. A hand-written config with no `"parallel"` checked with `--plan` would report the plan at 2 even
  where the load would drop to 1 - noted, not a flow the setup produces.