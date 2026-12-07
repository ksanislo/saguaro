# REVIEW-RESULT - win2-drafter-audit (item F) - review of ec20e9978..HEAD

VERDICT: MERGE-WITH-NITS

Reviewed `git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` (6 commits: the five steps 53a542d24, 6930556a6,
7cd3ba5d8, e58b18a35, a6ba97913 plus the report 06c6fa916) against PLAN-win2-drafter-audit.md and
REPORT-win2-drafter-audit.md. Seven Python files plus the report; no C++, no serve/. The report is accurate: every
finding I re-checked against the code holds, and the test counts and results match what I re-ran.

## What I verified (all CPU-only, repo venv, CUDA_VISIBLE_DEVICES=, one module at a time)

- Tests re-run at HEAD, all pass, matching the report: tools.test_qwen4_dayone 12 OK, tools.test_ds4_drafter 11 OK,
  tools.test_qwen4_dmtp 4 OK, tools.test_setup_qwen4 106 OK, tools.qwen4.test_qwen4_tools 9 OK.
- Linux behaviour identical (the feature-OFF check): exe() returns the bare name off win32 (tools/qwen4_dayone.py:45),
  so engine_default()/quantize_bin()/--engine produce the same strings as before (tools/qwen4_dayone.py:50, 204-209,
  234); default_lib() returns the same `~/llama.cpp/build/bin/libggml-base.so` string (tools/ds4/drafter_pack.py:174-175,
  185); Plan.run sends the same ASCII bytes curl got before (tools/qwen4_dayone.py:70-71 - the old text=True encoded
  the same str to the same bytes on Linux); npy_dir() returns the legacy path while it exists (engines/qfn/tools/
  qwen4_dmtp/dmtp_ref.py:40-44). The only Linux-visible change is disclosed: dmtp_ref's failure mode becomes a
  SystemExit naming DMTP_NPY_DIR instead of a FileNotFoundError where the legacy folder is absent (REPORT step 4).
- The engine-side claims in the report check out: the dense.txt parser is getline + `istringstream >>` (takes \r as
  whitespace between fields) at engines/qfn/src/core/mtp.cpp:365-373; experts.bin is fopen'd and closed through the
  RAII Closer at engines/qfn/src/core/mtp.cpp:418-423, so an idle server holds nothing; GGUFReader mmaps the GGUF at
  third_party/llama.cpp/gguf-py/gguf/gguf_reader.py:138 and no replace touches a GGUF; mtp_from_gguf's tmp is closed
  before its replace (tools/mtp_from_gguf.py:130 vs :140); main()'s shard memmaps are del'd before their replace
  (tools/ds4/drafter_pack.py:231-232); saguaro.py:933 spells saguaro-qfn.exe; tools/mm3/calibrate.py:40 uses the same
  `sys.platform == "win32"` check; .github/workflows/windows.yml:101 discovers tools/test_*.py.
- Locks/threads/stdout: no new locks anywhere in the diff; requant()'s `del raw` (tools/ds4/drafter_pack.py:161) runs
  after the ThreadPoolExecutor's with-block has shut the pool down, nothing is mapped at the replace (:163), and no
  nested acquire exists; no print/flush behaviour changed (Plan.say untouched).
- Generated file: serve/qfn_engine.py is not in the diff (git diff --name-only), so the source+generator rule is
  vacuously satisfied; the report's engine build exists as claimed (scratch/build-win2-drafter-audit with its
  QFN-BUILD.json stamp, src d2c32367d0293a9c) and nothing was executed from it.
- Tests exercise the change: the new/extended tests patch sys.platform both ways (no host dependence) and cover
  exe()/engine_default()/quantize_bin()/Plan.run (tools/test_qwen4_dayone.py), default_lib() and main()'s wiring
  (tools/test_ds4_drafter.py:138-165), npy_dir()/target() (tools/test_qwen4_dmtp.py), and the bytes-stdin contract
  (tools/test_setup_qwen4.py:1577-1578). One gap, a nit below.
- No secrets, no paths outside the repo in the code: the `/data/llm/...` string in dmtp_ref.py:33 is the pre-existing
  disclosed runtime fallback (a constant, not a read at import); `~/llama.cpp` is the user's home; the diff introduces
  no network, no env leaks.
- Hygiene: named-path commits (each step's diff touches only its files), single author, no Co-Authored-By /
  Claude-Session / Assisted-by lines in any of the six commit messages; the PLAN is uncommitted (shared
  info/exclude), the REPORT is committed - matching the plan's rule and the brief's expectation.

## Findings by severity

Nothing above nit. No correctness bug, no Linux behaviour change, no lock/thread/stdout hazard, no generated-file
or secret issue found.

### Nits (no action required to merge)

1. **The `del raw` fix has no test that runs requant() itself** - tools/ds4/drafter_pack.py:161 is the one changed
   line no test exercises: tools/test_ds4_drafter.py's RequantLib patches requant out for the wiring check
   (:161-162 of the test) and default_lib's two names (:147-153); calling requant() for real needs a ggml library
   via ctypes. Low risk (a one-line release after the pool's shutdown, on the source not the replace target), but
   "tests that really exercise the change" is not fully met for this line.
2. **Windows default lib name assumes MSVC output** - tools/ds4/drafter_pack.py:174: a MinGW-w64 CMake build keeps
   the lib prefix (libggml-base.dll), so the default would miss it there; MSVC (the usual Windows llama.cpp build)
   produces ggml-base.dll as claimed. --lib overrides, and the report lists loading it on a real PC as hardware-day
   item 2, so this is informational.
3. **--lib help text stale** - tools/ds4/drafter_pack.py:186 still says "libggml-base" though the Windows default is
   ggml-base.dll; the report carries this as its open question 2 (left so the sibling branch's lines match).
4. **Two new test files lack a trailing newline** - tools/test_qwen4_dayone.py (ends at :103) and
   tools/test_qwen4_dmtp.py (ends at :62); the diff shows "\ No newline at end of file" on both.
5. **Report line cites are base-relative in one place** - REPORT-win2-drafter-audit.md:29-30 cites main()'s shard
   memmap del/replace at ":222-223"; at HEAD those lines are tools/ds4/drafter_pack.py:231-232 (the +9 shift comes
   from this diff's own additions above them). Cosmetic.
6. **npy_dir()'s strip() is a small undisclosed behaviour edge** - engines/qfn/tools/qwen4_dmtp/dmtp_ref.py:40: a
   DMTP_NPY_DIR with surrounding whitespace is now stripped (previously used verbatim), and a whitespace-only value
   now falls back to the legacy folder instead of failing oddly. An improvement over the old behaviour; noted only
   for completeness.

## For the manager

- **GPU tests: none.** The diff is Python-only (no C++, no engine binary change); nothing in it needs a GPU run.
  The report's Windows hardware-day list (REPORT-win2-drafter-audit.md:134-146) is the operator's, not a test gap
  here. I ran no GPU code, no engine, no nvidia-smi.
- **Branch overlap is the one real decision left** (REPORT open question 1): the unmerged sibling win2-tools branch
  fixed the same two name findings (qwen4_dayone's exe names, drafter_pack's --lib) with near-identical diffs; take
  one or reconcile before merging both. Steps 2, 4, 5 of this branch are not covered by the sibling.