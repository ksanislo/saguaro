# g6 - mortar card batch 8 (test/p125-card8, HIP gfx1201, Maya-L, 20K read, 32K vs 1M) - FAIL 1.46x (bar 1.30x)

Round-1's 12x is gone: the latent cache pins 0 MiB at the load and grows with use (to 11.81 GB). What is left is ONE
difference, the prompt chunk size:

    ctx 32768:   20000-token read 103.4 s - glm prefill: 11 chunks of 1536 tokens (chunk wall ~8.3 s)
    ctx 1048576: 20000-token read 151.3 s - glm prefill: 16 chunks of 1024 tokens (chunk wall ~8.3 s)

Each chunk costs the same (~8.3 s: the copy lane streams the experts over PCIe, 10-15 GB/s, 73-86 GB per chunk), so 16
passes instead of 11 is the whole 1.46x. The chunk size must not depend on --max-context: find where the 1M ceiling
lowers the chunk (the prompt-buffer / chunk budget sized from max context, a VRAM reserve that scales with the ceiling,
or a chunk ramp keyed to it) and size it from what the conversation USES (elastic, like the cache now is). Logs on mortar:
/storage/llm/sag-cardtest/c8-glm1m/engine_{32768,1048576}.log. Rerun: the same pair (tools/card_tests/glm_pinned_start.sh,
CTXS="32768 1048576", OUT per run) - pass = ratio <= 1.30 and the same chunk count at both sizes.
