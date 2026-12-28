# REPORT-setup-hunt-144 - the setup on machines we do not own (1.4.4)

The whole non-interactive setup (`maya.set_up_qfn`, `--yes`) was run, end to end, for every row of the plan's
matrix - a machine it had not seen before. For each row the question is the plan's: does it end with a config
that starts, or with one plain sentence that says what is missing and what to do? One fault was found and
fixed; the rest of the matrix was already sound. Everything is pinned by the new module
`tools/test_setup_matrix144.py` (22 tests), which fakes the machine where the rows live - nvidia-smi's answer
(`S.out`), the RAM (`mem_gb`), the CUDA toolkit (`nvcc_candidates` + `S.nvcc_version`), the compiler (g++'s
answer), the disk (`shutil.disk_usage`), the home folder (`HOME`), the network (`S.download`, curl) - while the
PC check, the choices, the files step, the config writer and the plan check all run for real. No GPU, no
network: every command that would reach one is answered inside the test. "A config that starts" is judged by
the config the setup wrote (exe, args, the plan check's verdict from the fake `--plan` engine); a real engine
start on a real card is the manager's (below).

## The table

| Row | The machine | How it ends | Verdict |
|---|---|---|---|
| one 8 GB card | RTX 4060 8 GB, 96 GB RAM | config written; the slow layout is said ("below the layout", "scales this layout down"), the planner accepts it | starts - ok |
| 6 GB | GTX 1660 6 GB | one plain sentence with the numbers ("its 6 GB cannot hold the 6.0 GB ...") **and now the way out** ("a PC with more RAM / VRAM, or another model") | plain sentence - **fault fixed** (step 2) |
| two unequal cards | RTX A5000 24 GB + RTX 2070 8 GB | `--gpus 0,1`: the peer tier's config (`--peer-device`, no `--layer-split`), planner accepts it. Left to the picker: the 24 GB card alone - `best_gpus`' one-big-card rule (>= 20 GB), a documented choice, not silent (the layout line names the one card) | starts - ok |
| a card with a display | RTX 4060 8 GB, display_active=Enabled | config written; the reserve is the small-card-with-desktop rule's 1536 MiB | starts - ok |
| no card | nvidia-smi answers nothing | "no NVIDIA GPU found (nvidia-smi did not answer)" + the driver install hint | plain sentence - ok |
| 16 / 32 / 64 GB RAM | RTX 4060 Ti 16 GB + that RAM | config written, scaled (the slow layout said); 16 GB is over the 15.9 GB true minimum, never refused | starts - ok |
| a disk with 20 GB free | 111 GB model, 20 GB free | "not enough free space ... --models-dir" before anything downloads | plain sentence - ok |
| no network mid-download | --download-model, the body cut after 2 KiB | the file named with its byte counts ("after the download: 2,048 of ... bytes") + what to run; `setup.download`'s own cut (a server that cuts every try, Range ignored) ends in one plain line "could not finish downloading", the half file never marked done | plain sentence - ok |
| a partly downloaded model | a shard at the wrong size | not taken as done: offered resumable, and `--yes` stops cleanly ("Nothing was downloaded ... run ... again"); a file whole by size but damaged is refused by its sha256 in one line | plain sentence - ok |
| a path with a space | install folder and models folder with spaces | config written, paths whole, the start script quotes the install folder (shlex) | starts - ok |
| a user without a home folder | HOME at a folder that does not exist | config still written (the flow keeps its state under the install folder, not home) | starts - ok |
| an old CUDA | CUDA 11.8 with an sm_89 card | "nvcc 11.8 ... cannot build for these GPUs; they need CUDA 12.0 or newer" + the install hint | plain sentence - ok |
| (same row, other side) | Tesla P40 with only CUDA 13 | "... older than 13.0 (CUDA 13 dropped Volta and Pascal)" | plain sentence - ok |
| (same row, variants) | no nvcc at all / an --nvcc that does not answer | "the CUDA toolkit (nvcc) is not installed" + hint / "does not say its version" + the --nvcc hint | plain sentence - ok (step 3) |
| GCC 11 | g++ 11.4 default | builds: CUDA's matrix only caps g++ from above (cuda_gcc_max), gcc 11 is under every cap; config written | starts - ok |
| Python 3.9 | python3 fails saguaro.sh's ok_py | saguaro.sh refuses before any venv: "Python 3.10 or newer with venv is needed ..." + the install commands, exit 1, nothing half-made; saguaro.py and setup.py carry no 3.10+-only syntax (the future import, no match statements, no isinstance unions, no 3.10+ stdlib) | plain sentence - ok |

## What changed

- `tools/test_setup_matrix144.py` (new): the 22 tests above - the harness `Matrix.run_setup` and the card,
  RAM, disk/download, folder/toolchain classes. The menu texts are untouched (Ken's).
- `saguaro.py` (step 2): check_pc's two `QF.unsupported` refusals (the cards before the picker, the cards
  `--gpus` named) now carry the hint step 2's own refusal of the same reason says - the one plain sentence a
  too-small card's setup ends with now says what is missing AND what to do.

Files: `saguaro.py`, `tools/test_setup_matrix144.py`. No C/C++/HIP/CUDA file changed - **no HIP check owed**
(no file of this branch has a HIP part), no CUDA build owed (Python only).

## Tests run and results

`tools/test_setup_matrix144.py`: 22 tests, OK. The whole named family, one module at a time, all OK
(1237 tests, 1 skipped): test_setup_qfn 238, test_setup_matrix144 22, test_setup_all_gpus 4, test_setup_amd 39,
test_setup_buildlog 6, test_setup_clangcl 48, test_setup_dash 45, test_setup_data_folder 14,
test_setup_download 5, test_setup_ds4 137, test_setup_engine_env 16, test_setup_find_models 19,
test_setup_glimmer 50, test_setup_hy4 39, test_setup_ik2 76, test_setup_intel 14, test_setup_ling 39,
test_setup_memlock 9, test_setup_menus 22, test_setup_mm3 38, test_setup_model_folder 35,
test_setup_nemochonk 32, test_setup_plan 62, test_setup_preview 26, test_setup_quant_choices 8,
test_setup_qwen4 131, test_setup_restored 17, test_setup_server_settings 11, test_setup_tui 25,
test_setup_vswhere 10. Outputs under `scratch/reg-*.txt`, `scratch/matrix1-run*.txt`.

## GPU runs left to the manager

Nothing in this change needs a card: the fix is a setup message, the tests fake every machine fact and run no
engine, no compiler, no nvidia-smi. If the manager runs the matrix on real cards, what a run must show: the
8 GB card and the thin-RAM PCs write the scaled config and the engine starts on it with the loud slow-decode
warning the setup said; the 6 GB card's setup ends at the one sentence with the numbers and the way out; the
24+8 pair with `--gpus 0,1` starts on the peer tier; the display card keeps its 1536 MiB reserve.

## Open questions

- The unequal-card pair left to the picker takes the 24 GB card alone (best_gpus' >= 20 GB rule). Pinned as
  the documented choice; whether a 24+8 box should be OFFERED the pair is a menu decision (Ken's texts stay).
- The harness runs the Qwen3.8-Flash-Next flow (the flagship); check_pc is the code every family shares, and
  the AMD/Metal PC checks have their own modules (test_setup_amd, all green). A matrix run on the hip backend
  (sysfs topology instead of nvidia-smi) is not covered here.
- `setup.py:433` leaves `/proc/cpuinfo` unclosed (a ResourceWarning in the test output, pre-existing,
  cosmetic): not touched - outside this plan's rows.