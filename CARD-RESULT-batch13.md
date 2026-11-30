# g11 - mortar card batch 13 (test/p125-card13 = dev 74e9466f1 + g11 + p125z; build-hip, gfx1201) - FAIL: VRAM overcommit on one 16 GB card

Progress: the device pick is right now - "saguaro hy4: GPU0 opened: AMD Radeon RX 9070 XT, gfx1201, 17.1 GB total, 16.8 GB free".
Config: CARD-config-mortar.json's args (--max-context 32768/131072/1048576, --chunk 2048 --kv q8 --reserve-gb 0.5, no --tp),
HY4_HOT=1, SAGUARO_PCIE_SAFE=1; the model (117 GB) is bigger than mortar's 96 GB RAM.
- 32768: "saguaro hy4: GPU 0: cudaMalloc 198 MiB: out of memory" ~8 s into the load.
- 131072: the load completes, then the warm-up fails: "saguaro ds4 iq: the light sets' scratch (64 MB) failed" -> "the warm-up:
  a kernel failed (above)". Full log: CARD-engine-131k-batch13.log (committed beside this file).
- a plain server start at 131072: the same warm-up failure.
So the plan places more on the card than ROCm leaves for the engine's own later allocations (hipBLASLt workspace, the iq scratch,
the warm-up's buffers). Fix in the engine, not the config: on HIP the VRAM plan must reserve every allocation it makes after
placement (list them: the iq light-set scratch, hipBLASLt workspace, warm-up buffers, the 198 MiB one) before it sizes the
expert residency, and a later allocation that still fails must give back experts (as the other engines' "expert cache gives
way") instead of ending the load. Print the plan's VRAM budget line (placed / reserved / free) as the T4 build does.
Rerun on mortar: the same three; pass = loads at 32768/131072/1048576, the memory figures within the bars, 20K + 60K reads answer.
