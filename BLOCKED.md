# BLOCKED

The CUDA build for sm_61 required by ref/RULES.md cannot be run on this host: the only CUDA toolkit installed is 13.1, whose nvcc rejects Pascal (compute_61), and no CUDA 12.x is installed here.

Why: PLAN-gl-grow-fail-141.md line 2 makes ref/RULES.md binding, and ref/RULES.md line 4 requires "Build for CUDA sm_75 and sm_61, HIP syntax check, CPU tests". The review instruction names the CUDA compiler as /usr/local/cuda-13.1/bin/nvcc. Configuring with -DCMAKE_CUDA_ARCHITECTURES="75;61" fails at enable_language(CUDA): `nvcc fatal : Unsupported gpu architecture 'compute_61'`. `nvcc --list-gpu-arch` on CUDA 13.1 starts at compute_75. The project's own saguaro.py:3281 documents the same limit ("CUDA 13 cannot build for Volta or Pascal, install CUDA 12.x").

What was tried: (1) configured scratch/build-cuda with MAYA_ENABLE_CUDA=ON, MAYA_BUILD_TESTS=ON, -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc, -DCMAKE_CUDA_ARCHITECTURES="75;61" — failed at the compiler test on compute_61. (2) Reconfigured with -DCMAKE_CUDA_ARCHITECTURES="75" and built glimmer_model + glm_grow_fail_test: exit 0, libglimmer_model.a linked, and the CUDA-built glm_grow_fail_test reports OK (264 checks). (3) Confirmed /usr/local/cuda resolves to cuda-13.1 and no cuda-12.x directory exists under /usr/local. Out-of-worktree toolchains (/data/llm/toolchains) were not searched, per the worktree rule.

What would unblock it: a host with CUDA 12.x (or a second toolkit) on which the same configure runs with -DCMAKE_CUDA_ARCHITECTURES="75;61" and builds glimmer_model + glm_grow_fail_test. The code change itself is verified on this host for CPU, CUDA sm_75 and HIP gfx1201; only the sm_61 codegen verification is outstanding. The coder cannot fix this — it is a host toolchain gap, not a code defect.
