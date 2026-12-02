# CARD RESULT (manager, mortar RX 9070 XT, ROCm 7.1, 12-02 07:11 MST) - FIX-FIRST: the setup looks for a CUDA build path

FIX-FIRST

Good: `cmake --build build-hip --target saguaro-ling` on mortar's test tree (test/l6 423fb08c0) - rc=0, the first real
HIP build of saguaro-ling (gfx1201).
Bad: `SAGUARO_LING_HIP_TEST=1 ./saguaro.sh --setup --no-start --yes --model ling-3.2-air-maya-s --model-dir
/storage/llm/models/Ling-3.2-air-Maya-S` (full log: CARD-setup-20261202.log):
    Compiling Saguaro for AMD gfx1201 ...
    [ok] the engine: 1 s ...
    [ok] engine compiled: /storage/llm/sag-cardtest/build/saguaro-ling
    [X]  the engine was not built (/storage/llm/sag-cardtest/build/saguaro-ling)
On AMD every other engine lives in build-hip/ (build-hip/saguaro-ds4, build-hip/qfn/saguaro-qfn ...) - Ling's setup
path (LING_TARGET / the ling engine path in saguaro.py, the config's "exe") still names build/. Make Ling's engine path
follow the backend like the other families (HIP -> build-hip), check the "[ok] engine compiled" line names the real
file, and add a test in tools/test_setup_ling.py / test_setup_amd.py for the HIP path. Keep the gate as you have it
(SAGUARO_LING_HIP_TEST=1). No GPU here; the manager reruns the card.
