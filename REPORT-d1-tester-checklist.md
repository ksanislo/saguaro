# REPORT - D1: docs/TESTING.md, the tester's checklist (Qwen4 first), linked from README + SETUP + the issue template

Plan: ./PLAN-d1-tester-checklist.md, base dev (1.2.9-dev), branch `saguaro/q1-d1-tester-checklist`.
Docs-only plan: no GPU touched, no engine built, nothing outside the worktree read, written or run.

## What changed

1. **docs/TESTING.md (new, 90 lines)** - the page testers (and their AI assistants) follow after installing a
   release, in house doc style:
   - the six steps the plan names: 1) `./saguaro.sh --report` (what the file holds - cards, drivers, RAM, the
     config's quant + context, log lines - and that it is safe to attach); 2) `./saguaro.sh --bench` per model
     (`--config saguaro-<model>.json`), writing/reading, drafting as set, `saguaro-bench.txt` folded into
     `--report`; 3) a long conversation or document near the chosen context, naming that **Qwen4 reserves its
     context's K/V on the card up front (1.2.9)** so a card can run short there (the page's load-bearing
     sentence, from the plan and from the qwen4-branch history - see open questions); 4) one picture question
     (with the `--no-vision` skip); 5) the usual client (opencode / Open WebUI / Claude Code) via `/v1` or
     `/v1/messages` with **tool calls and thinking on** doing one real piece of work; 6) what to send when
     something fails: `maya-setup.log` (the setup's whole output), the engine log's last ~20 lines
     (`saguaro-<model>.log` beside the config, or the config's `"log"` entry), and the low-RAM-box kill
     (Ubuntu `systemd-oomd`, `journalctl -b | grep -i systemd-oomd`, the `systemd-oomd killed ...` line -
     links the SETUP.md note).
   - **Windows section**: `START-SAGUARO.bat --check` output (Visual Studio, CUDA toolkit, driver, RAM and
     page file), the **first** errors from `build-engine.log` when the engine will not compile (the screen
     shows only the last lines), and the memory pinning / page file note (commit capacity = GPU allocations +
     pinned RAM tier; `--check`'s recommendation; links WINDOWS.md and AMD_SAGUARO.md#windows).
   - **Mixed-card section**: the engine log's per-card lines as the finding - which card a one-GPU model took,
     the arch path each card runs, the split sizes a layer split gave each card - pasted by hand at load, with
     the note that `--report` picks speed and error lines only (checked: saguaro.py:5809 REPORT_LINES).
   - "Sending it": the test-report issue template link
     (`.../issues/new?template=test-report.md`), paste-don't-paraphrase, never add an API key.
2. **.github/ISSUE_TEMPLATE/test-report.md (new)** - the issue form with these fields: version, model/quant/
   context, one checkbox per step (`--report`, `--bench`, long conversation near the context with the Qwen4
   K/V note, picture, client + tool calls/thinking, "something failed"), the failed-thing paste block (setup
   lines / log's last ~20 / the oomd kill), a Windows fold-out (`--check` output, build-engine.log's first
   errors, page file recommended vs set) and a mixed-card fold-out (the per-card log lines). The header
   comment says paste, do not paraphrase, and never add an API key.
3. **Links**: README.md - one sentence at the end of the Tested on note ("Have one of these machines and a new
   release: here is what to test and send"); docs/SETUP.md - one sentence in the intro ("Once it runs, what we
   ask a tester to run and send for a release"). Table rows untouched.
4. **CHANGELOG.md** - one bullet in the 1.2.9 draft (house style for user-facing changes), describing the page,
   the template and the links.
5. **tools/test_docs_testing.py (new, 4 tests)** - the plan's "tools/test_docs_*.py style" test: the page
   exists and README + SETUP link it; the page carries the six steps and both special sections with their
   named artifacts; the template asks for the same fields (>= 6 checkboxes, no `api_key`); every link and the
   three anchors in the page resolve (anchor = the target file's heading slug).

## Files changed

| File | Change | Commit |
| --- | --- | --- |
| docs/TESTING.md | new | fc595c83f |
| .github/ISSUE_TEMPLATE/test-report.md | new | 108bba6c3 |
| README.md, docs/SETUP.md, CHANGELOG.md | link sentences + 1.2.9 bullet | cdfa2af8e |
| tools/test_docs_testing.py | new | 33e0843c2 |
| REPORT-d1-tester-checklist.md | this report, force-added past the shared REPORT-*.md exclude | (last) |

## Tests run (CPU-only, one module at a time)

| Module | Result |
| --- | --- |
| `tools.test_docs_testing` (the plan's test, new) | **4 OK** |
| `tools.test_readme_models` (sibling; my README edit touched its "Tested on" table region) | **1 OK** |
| `tools.test_docs_new_engines` (sibling; reads README/docs/SETUP.md, which I edited) | **7 OK** |

Run with `/opt/llm/saguaro/.venv/bin/python -m unittest <module> -v` from the worktree root.

## GPU tests left to the manager

**None.** This plan is docs-only: no CUDA/HIP binary was built or run, no engine, no nvidia-smi, no server. The
page it writes asks *testers* to run `--report`/`--bench` on their own cards - that is the point of the page,
not a step of this run.

## Open questions

1. **"Qwen4 1.2.9 reserves its K/V up front"** is written into TESTING.md as the plan says. The Qwen4 model
   itself (`qwen4exp`, tools/qwen4/, commit 85bb7c247 "Qwen4 13 ... the K/V is set aside up front") is not in
   dev yet - it lives on the qwen4 branches - and a later branch (2c47c9098, opus-qwen4-kv) moves the default
   to int8 K/V with `--kv-resident` spill. If the release ships that shape, the sentence "reserves ... up
   front" may need one word of tuning; the page deliberately does not quote a per-card GB figure (that is
   the setup's own line: "the K/V is set aside up front: 12 GB of this card").
2. **The tools-suite count**: docs/RELEASE-CHECKS.md and the CHANGELOG's C2 bullet name the tools discovery as
   1849 tests; this module adds 4 (1853 under discovery). The count was not re-verified because the run
   constraint allows only the plan's named modules (a full `discover -s tools` was not run), and the house
   has carried count drift as a known open question since C2. RELEASE-CHECKS.md was left untouched for the
   manager to re-cut with the release check.
3. **Issue template conventions**: the repo had no `.github/ISSUE_TEMPLATE/` before, so the frontmatter
   (`name: "Test report"`, `title: "[test] "`) and the absence of `labels:` are a first, not a matched
   convention; GitHub picks a `.md` template up automatically at
   `https://github.com/ksanislo/saguaro/issues/new?template=test-report.md` (the URL the page uses).
4. The Windows `--check` field list follows the plan (Visual Studio, CUDA, driver versions); WINDOWS.md also
   says `--check` reports RAM and page file, which the page asks for too - if the real output ever drops one
   of those lines, the page's ask is the thing to adjust, not the tool.
