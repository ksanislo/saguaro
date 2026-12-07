# REPORT-win2-drafter-audit - item F: the drafter builders on Windows (1.3.6)

The plan (PLAN-win2-drafter-audit.md, this worktree's copy of PART2-ALL.md's item F): audit the drafter builders -
tools/mtp_from_gguf.py, tools/mtp_rt.py, tools/ds4/drafter_pack.py, engines/qfn/tools/qwen4_dmtp, tools/qwen4_dayone.py
- for what would break on Windows without hardware: os.replace/rename over open or memory-mapped files (close/del
np.memmap first), file locking, hard-coded '/' or /tmp paths, text-mode newline issues on binary writes, missing
fcntl/resource imports; fix with portable code, keep Linux behaviour identical, run the touched tools' tests.
Base: saguaro/dev (ec20e9978). Five commits, seven files, all Python. No GPU run, no engine run, no nvidia-smi;
nothing outside the worktree read, listed or written.

## The audit

Every named file read in full, plus what they reach: tools/_paths.py (the MTP tools' gguf-py lookup),
tools/qwen4_fit.py + tools/data_folders.py + tools/strata_tokenizer.py (qwen4_dayone's imports), the engine's readers
of the files these tools write (engines/qfn/src/core/mtp.cpp's dense.txt index at :364-372 and experts.bin load at
:418-445), gguf-py's GGUFReader (third_party/llama.cpp/gguf-py/gguf/gguf_reader.py:137-138), and the siblings the
setup calls beside them (saguaro.py's qfn_drafter_step at :10262-10275, ds4 drafter_pack's caller at :8013).
Category by category, the plan's five:

- **os.replace/rename over open or memory-mapped files** - one finding, fixed (step 3): drafter_pack.py's requant()
  held `dspark.bin`'s `np.memmap` open across the `.part` replace. The mapping is on the SOURCE (dspark.bin) and the
  replace moves `dspark-<name>.bin`, so nothing breaks today - but the plan's rule is no mapping alive at a replace,
  and `del raw` now runs between the thread pool's shutdown and the move. Everything else checked and safe:
  - mtp_from_gguf.py's `experts.bin.tmp` -> `experts.bin` replace (:140): the tmp is closed (the `with` ended), and
    nothing holds the destination - the engine opens experts.bin with fopen and closes it through a RAII Closer
    (engines/qfn/src/core/mtp.cpp:418-422), so an idle server holds nothing. gguf-py's GGUFReader does mmap the GGUF
    itself (gguf_reader.py:138, held for the reader's life), but no replace here touches the GGUF - the outputs go
    to --out, a different folder's different files.
  - drafter_pack.py main()'s shard memmaps: `del raw` inside the loop closes each shard's mapping before the next
    rebinds it, and the last one before the `.part` -> dspark.bin replace (:222-223). Checked, correct as written.
- **file locking** - no new locks or long-lived handles anywhere in the named files. The only handles that outlive
  an expression were the memmaps above (all released before any replace) and dmtp_ref.py's
  `json.load(open(config.json))` - fixed to a `with` block (step 4; CPython closed it at once by refcount, but an
  open handle is exactly what Windows holds files with, and an exception mid-parse would have left it to the GC).
- **hard-coded '/' or /tmp paths** - three findings, all fixed:
  - dmtp_ref.py:33 defaulted DMTP_NPY_DIR to `/data/llm/saguaro-dm1-dmtp-data/npy`, one dev box's folder: on a
    Windows PC target() could only die with a FileNotFoundError on a path that cannot exist there (step 4).
    `npy_dir()` now resolves DMTP_NPY_DIR (an empty value counts as unset), else the legacy folder while it is
    there (the dev box behaves exactly as before), else a SystemExit naming DMTP_NPY_DIR and what the folder holds.
  - qwen4_dayone.py's `--engine` default and quantize_bin() spelled saguaro-qfn / llama-quantize bare - Windows'
    CMake appends .exe, so step 5 never found a built engine ("later (no engine built yet)" beside a built
    saguaro-qfn.exe) and step 4 never found llama.cpp's quantizer (step 1). `exe()` appends .exe on
    `sys.platform == "win32"` (the tools' check, as mm3/calibrate.py's TP gate uses); engine_default()/quantize_bin()
    go through it. saguaro.py:933 already spells the same saguaro-qfn.exe for the setup.
  - drafter_pack.py's `--requant --lib` default spelled `~/llama.cpp/build/bin/libggml-base.so` - a library Windows
    never produces (llama.cpp's CMake names it ggml-base.dll there, no lib prefix), so --requant without --lib could
    only fail to load (step 3). `default_lib()` picks the name by the same check, same folder.
  Everything else is portable: pathlib throughout, expanduser for ~, argparse for every input path, _paths.py's
  grandparent guard for a shallow install (its comment names G:\Strata), HF repo paths joined with `/` (PurePath
  parses both separators on Windows; curl's --create-dirs makes the folders). dump_dmtp_taps.cpp:22's `/data/llm/...`
  is a build-command comment, not code.
- **text-mode newline issues on binary writes** - one finding, fixed (step 2): qwen4_dayone.Plan.run fed curl's
  `--config` stdin in text mode - the token's header line ended in a newline Windows' subprocess text pipes
  translate to CRLF (Linux sends LF), the one place the tool's output differed by OS. The stdin now goes as UTF-8
  bytes (input encoded, text=True dropped - nothing is captured, so text mode only ever affected the input).
  Verified elsewhere: every binary write in the named files is "wb" or np.tofile (mtp_from_gguf's experts.bin /
  dense.bin / draft_vocab.bin, mtp_rt's, drafter_pack's dspark.bin + .part, dmtp_ref's case OUT.bin) - no binary
  ever goes through a text stream. The text files these tools write (dense.txt, dspark.json, qwen4-dayone.json) do
  come out CRLF on Windows; checked safe: the engine's dense.txt parser is getline + `istringstream >>`
  (mtp.cpp:364-372), which takes \r as whitespace between fields and leaves the trailing one unread, and both .json
  files are read by Python's json.
- **missing fcntl/resource imports** - none of the named files imports fcntl, resource or termios (grepped); nothing
  to guard. No /proc reads, no os.fork, no signals, no shell=True in any of them either (swept while reading).

Found already portable, verified, not touched: tools/mtp_from_gguf.py and tools/mtp_rt.py (the plan's first two -
pathlib, "wb" writes, the one replace with both files closed, no paths of their own beyond argparse; the GGUF's
mmap is read-only and never a replace target), dmtp_check.py (a with-block binary trace reader, paths from argv,
no writes), drafter_pack.py's main() replace path (above), dspark_config()'s `read_text()` without an encoding -
a non-UTF-8 checkpoint config.json would raise UnicodeDecodeError, a ValueError the function already catches and
answers with {} (the geometry left to pack_gguf.py's own defaults).

## What changed

**Step 1 (53a542d24) - tools/qwen4_dayone.py's two build programs get their Windows names.** exe() (:42),
engine_default() (:48), quantize_bin() through it (:203), --engine's default through engine_default() (:234).
Linux identical: exe() returns the bare name there, so the default and the found path are the same strings as before.
**tools/test_qwen4_dayone.py (new)** - 9 tests: exe()/engine_default()/quantize_bin() on both sides, the Windows
side with sys.platform patched to win32 and the bare-name side to linux (windows.yml:101 discovers tools/test_*.py
on a Windows runner, so neither side may read the host's platform).

**Step 2 (6930556a6) - Plan.run's stdin goes as bytes.** The curl --config token line reaches the child as UTF-8
bytes on every OS; no translation can happen. Linux identical (the same ASCII bytes). tools/test_qwen4_dayone.py's
PlanRun: the exact bytes, None without stdin, a dry run runs nothing.

**Step 3 (7cd3ba5d8) - drafter_pack's --requant.** default_lib() (:171, ggml-base.dll on Windows, libggml-base.so
elsewhere, same ~/llama.cpp/build/bin folder) and requant()'s `del raw` between the pool's shutdown and the .part
replace (:161). Linux identical: the .so name and the same path string; the del releases a mapping Linux would not
have objected to. tools/test_ds4_drafter.py's RequantLib: the two defaults (patched both ways) and main() wiring the
default into requant().

**Step 4 (e58b18a35) - the DMTP reference's target folder.** dmtp_ref.py's npy_dir() (:36) replacing the hard-coded
NPY default, target() through it (:324), DMTP.__init__'s config.json in a with block (:107). Linux identical where
the legacy folder exists; elsewhere the failure is the instruction instead of the traceback.
**tools/test_qwen4_dmtp.py (new)** - 4 tests, loading dmtp_ref by file location (as test_qwen4_tools.py loads the
QFN reader): the env wins, an empty env is unset, the legacy folder only while it is there (isdir patched both ways,
no host dependence), target() loads embd.npy mapped + head.npy whole.

**Step 5 (a6ba97913) - test_setup_qwen4's token-stdin test takes the bytes.** Step 2's change turned kw["input"]
into bytes and the module's `assertIn("hf_secret_value", kw["input"])` died with a TypeError; the assertion now says
the stdin is bytes (the contract the fix pins) and the token is in them. The other 105 tests unchanged.

Files: tools/qwen4_dayone.py, tools/ds4/drafter_pack.py, engines/qfn/tools/qwen4_dmtp/dmtp_ref.py (the fixes);
tools/test_qwen4_dayone.py, tools/test_qwen4_dmtp.py (new), tools/test_ds4_drafter.py, tools/test_setup_qwen4.py
(the tests). serve/ untouched; no C++ file touched.

## Tests run and their results (repo root, /opt/llm/saguaro/.venv/bin/python, CUDA_VISIBLE_DEVICES=, one at a time)

- tools.test_qwen4_dayone - 12 OK (at step 2 and again at HEAD)
- tools.test_ds4_drafter - 11 OK (at step 3 and again at HEAD; the 8 existing are the Linux-identity check)
- tools.test_qwen4_dmtp - 4 OK (at step 4 and again at HEAD)
- tools.test_setup_qwen4 - 106 OK (after step 5; it drives qwen4_dayone's dry runs, so step 1-2's changes had to
  hold there too)
- tools.qwen4.test_qwen4_tools - 9 OK (the qwen4 toolchain suite - make_synthetic, crosscheck's dry run naming
  mtp_from_gguf.py; the nearest existing coverage of the audited-unchanged MTP tools)
- py_compile clean on every file the commits touch.

Not run: tools/test_setup_qfn.py (it asserts saguaro.py's setup *calls* mtp_from_gguf.py with a mocked run - the
wiring, not the tool; neither saguaro.py nor mtp_from_gguf.py is in this diff).

## The plan's checks

- **The engine build** (Linux behaviour identical): tools/build.py into the NEW dir scratch/build-win2-drafter-audit
  under nice -n 19 (llama.cpp fetched at the pin into the gitignored third_party/, CUDA 13.1's nvcc, sm_75): rc 0,
  [88/88], saguaro-qfn linked (108,633,752 B), the stamp at QFN-BUILD.json (src d2c32367d0293a9c, 2026-12-07 02:28).
  The compilers' warnings de-duplicate to exactly the nine pre-existing sites - layer.cpp 609/3255/3326/3618/3768,
  conversation_file.cpp 1395/1540, verify.cpp 3778, generate.cpp 17535 (build-engine.log, gitignored) - none
  reachable from a Python-only diff, which this is (git diff ec20e9978..HEAD: seven .py files). The build ran
  beside the commits and compiled the same C++ the tree has; no engine binary was run.
- **Windows compile check** (tools/win_syntax_check.py): N/A - no C++ file is touched, and its live check would need
  the xwin SDK outside the worktree (unreadable from here by rule).
- **windows.yml** discovers tools/test_*.py on a Windows runner (the tools step is continue-on-error until it goes
  green once): the two new test modules join it; both patch sys.platform both ways, so they hold on any host.

## What still needs the Windows hardware day

1. qwen4_dayone on a real PC: step 4 finding llama-quantize.exe (build-qwen4/bin then build/bin), step 5 running
   saguaro-qfn.exe --print-path, and the curl token download (the bytes fix makes the config line identical on
   every OS - confirm curl takes it).
2. drafter_pack --requant loading ggml-base.dll through ctypes on a real PC - and the folder question below.
3. mtp_from_gguf.py / mtp_rt.py over a real NextN GGUF on Windows: the writes and the experts.bin replace with the
   server idle (the engine closes experts.bin through its Closer, so an idle box holds nothing - confirm).
4. dmtp_ref.py on Windows with DMTP_NPY_DIR set (the legacy default does not exist there): accept/case over a real
   dump, and dump_dmtp_taps.cpp compiled against a Windows llama.cpp build (llama-taps.patch applied to that tree).
5. The replace-over-a-running-file story in general: Windows' os.replace fails on a destination another process
   holds - the tools' own handles are all closed before their replaces (this audit), but re-packing over a live
   server's open pack file is the operator's stop-first rule, unchanged.

## Open questions

1. **Overlap with the sibling win2-tools branch** (unmerged, based on the same ec20e9978): its steps 1-2
   (6548e99cc, 3477c23f7, 42a2dba92) fixed the same two name findings (qwen4_dayone's exe names, drafter_pack's
   --lib) with the same approach - this branch's steps 1 and 3 land near-identical diffs for them, so the manager
   should take one or reconcile the two; steps 2, 4, 5 here (the stdin bytes, the DMTP target folder, the test
   assertion) are not covered by that branch, whose audit did not reach engines/qfn/tools/qwen4_dmtp.
2. drafter_pack.py's --lib help still says "libggml-base" though the Windows default is ggml-base.dll (the same
   cosmetic note the sibling branch's review carried; left as-is so the two branches' lines match).
3. dspark_config()'s `read_text()` without an encoding: a non-UTF-8 checkpoint config.json loses its geometry
   silently (the ValueError catch answers {}). Add encoding="utf-8"? Left untouched - the checkpoint's config.json
   carries geometry keys in practice, and the catch keeps it graceful.
4. Whether dmtp_ref.py should keep the legacy /data/llm default at all once the dev boxes move (kept: it is the
   dev box's behaviour, and npy_dir() says so when it is gone).

## Hygiene

Named-path commits (git add of the files each step touched, never -A), no attribution lines; the PLAN left
uncommitted per the plan's rule; this report force-added past the shared info/exclude that names it - the house
way. scratch/ (the build dir, its log) and build-engine.log are gitignored; third_party/llama.cpp (the build's
fetch) is gitignored (.gitignore:34). No GPU run, no engine run, no nvidia-smi; the build compiled, nothing was
executed from it.