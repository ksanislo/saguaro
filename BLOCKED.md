BLOCKED: the plan's =61 configure+build check arm cannot run on this host - it requires a CUDA 12.x toolkit, and the host has only CUDA 13.1, whose nvcc refuses sm_61.

## Why

PLAN-qfn-dlcm-strip.md's Checks line requires "configure + build twice - CMAKE_CUDA_ARCHITECTURES=75 and =61
(nvcc /usr/local/cuda-13.1/bin/nvcc, -j 16, nice) - and show the grep counts for both". The =61 arm cannot be
configured on this host: CMake's compiler test hands /usr/local/cuda-13.1/bin/nvcc
`--generate-code=arch=compute_61,code=[compute_61,sm_61]` and nvcc 13.1 answers "Unsupported gpu architecture
'sm_61'" (CUDA 13 dropped Pascal). The host carries no CUDA 12.x: /usr/local holds only cuda, cuda-13 and
cuda-13.1 (all 13.1); /usr/bin/nvcc is absent. This is the standing machine gap bl24/bl38/bl51 recorded - "the
sm_61 compile the tree owes since 1.2.5" (REPORT-bl51-cmake-native-arch.md open question 2, in the git history) -
not something this task introduced. It is a missing tool on the host, not a defect in the diff: the fix, the
build-tree check, the CHANGELOG and every other plan-named check are done and were re-verified here (see
REVIEW-RESULT.md).

## What was tried

- Reproduced the failure myself: a minimal CMake project (scratch/rev-arch61: CMAKE_CUDA_ARCHITECTURES=61,
  CMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc) - "Configuring incomplete, errors occurred" (the compiler
  test refuses sm_61). The coder's scratch/arch61 shows the same.
- Confirmed no CUDA 12.x on the host (the /usr/local listing above; no 12.x candidate anywhere).
- Verified everything else the plan names, myself, on this host, all reproducing the coder's report:
  - the =75 configure+build: scratch/build-75 builds RC 0, every artifact present (saguaro-glm/ds4/mm3/hy4/ik2/ling,
    qfn/saguaro-qfn, libsaguaro_kq.so, libsaguaro_kq_tab.so), grep counts 0 everywhere,
    tools/check_qfn_dlcm.py PASS (scratch/rev-check-75.log);
  - the =61 command database through the coder's documented nvcc shim: scratch/build-61 -
    tools/check_qfn_dlcm.py PASS (scratch/rev-check-61.log: every present Maya target carries -dlcm=ca on all its
    CUDA compiles; saguaro-qfn/strata/saguaro_kq/saguaro_kq_tab carry none), build.ninja FLAGS count 77 (all Maya)
    - matching scratch/dlcm-grep-counts.txt;
  - CPU ctest: 153/153 passed, RC 0 (scratch/rev-ctest-cpu.log);
  - HIP syntax check (the plan's exact command): RC 0, "src/ 101 of 101, engines/qfn 82 of 82 HIP compiles clean
    for gfx1201" (scratch/rev-hip-check.log);
  - check_non_linux: RC 0, 33/33 sources, stub syntax 15/17 (2 designed SKIPs, named), 642 entry points (scratch/rev-check-non-linux.log).

## What would unblock it

A CUDA 12.x toolkit on the build host (the manager's CI box or the P40's build host) - not installable here under
this run's rules - then either:

    tools/ci/build_matrix.sh --only old --old-nvcc <CUDA 12.x nvcc> --llama-dir <checkout>

(its old leg configures for 60;61;70 and now runs tools/check_qfn_dlcm.py after the configure), or by hand: a
CUDA 12.x `cmake -DCMAKE_CUDA_ARCHITECTURES=61 -DSAGUARO_QFN=ON ...` + build +
`ninja -t commands saguaro-qfn | grep -c -- -dlcm=ca` (expect 0) and the Maya targets' greps (expect the counts
in REPORT-qfn-dlcm-strip.md).

Or the manager rules the =61 build arm standing debt (the bl24/bl38/bl51 precedent) given that the
command-database half - the issue #30 shape the plan's check asks for: a Pascal configure's
`ninja -t commands saguaro-qfn` carrying no -dlcm=ca while the Maya targets still do - passes here, and merges.