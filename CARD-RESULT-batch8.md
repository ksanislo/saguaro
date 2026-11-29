# g11 - mortar card batch 8 (test/p125-card8 = dev + g6 + p125u + g9 + g11; build-hip, gfx1201) - FAIL: the load dies in 9 s

Box: RX 9070 XT 16 GB (rocm-smi GPU[0], 60 MB used = free) + the Ryzen's Raphael iGPU 2 GB (GPU[1], ~1.3 GB used by
the desktop), 96 GB RAM. Model: Hy4-Flash Maya-S IQ2_S (117 GB on disk = MORE than RAM), pack built on mortar with
tools/hy4/pack_gguf.py (1503 tensors, 42 layers + MTP + DFly2). Config: CARD-config-mortar.json (mangonel's fast
settings, --tp dropped, --max-context 32768 / 131072, --kv q8 --reserve-gb 0.5, "gpu": [0]).
Both runs (tools/mem_vs_ctx.py at 32768, and a plain server start at 32768) end the same way, before any placement line:
    starting the engine: reading the model's weights ...
    Hip error: 'out of memory'(2) at .../hipblaslt/library/src/amd_detail/hipblaslt.cpp:147
    the model failed to load: the engine exited before it was ready
Find out, in this order: (1) which HIP device the engine opened - if it is the 2 GB iGPU, device selection is wrong
(the server's "gpu": [0] vs HIP's own order; QFN/GLM/Inkling configs with the same "gpu": [0] run on the 9070 XT);
(2) whether hipBLASLt's handle/workspace is created AFTER the engine sized its VRAM plan (it must be reserved first);
(3) the RAM path for a model bigger than RAM (O_DIRECT experts, see the AMD host-memory notes) - nothing printed yet.
Print the device name + free VRAM at the start (as the other engines do). Rerun on mortar: the same two starts; pass =
the load finishes at 32768 and 131072, a 20K read answers, RSS / pinned at 131072 within +5 % of 32768.
