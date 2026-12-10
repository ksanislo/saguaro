# Speeds

What you can expect by cards, RAM and model. Each cell is **writing / reading** in tokens per second: writing an answer, then
reading a prompt. Context size is not listed because elastic memory keeps it from changing the speed.

| Machine | Qwen3.8-Flash-Next | Qwen4-35B-A3B | GLM-5.3-Flash | DeepSeek-V4.1-Flash | MiniMax-M3.1-Flash | Hy4-Flash | Ling-3.2-air | Inkling 2 Mini |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **4x Tesla T4** 16 GB<br><sub>256 GB RAM</sub> | **45.4** / 953<br><sub>UD-Q4_K_XL</sub><br>**26.4** / 632<br><sub>Q8_0</sub> |  | **17.3** / 364<br><sub>Maya-L IQ3_S</sub> | **21.1** / 382<br><sub>GSQ-RCO IQ2_XS</sub> | **7.7** / 191<br><sub>Maya-S</sub> | **~32** / ~590<br><sub>Maya-S IQ2_S</sub> | **32.0**<br><sub>Maya-S, 131072 ctx, drafting on: 25.2 with it off</sub> | |
| **2x Tesla T4** 16 GB<br><sub>256 GB RAM</sub> | **25.6** / 721<br><sub>UD-Q4_K_XL</sub> | **97.9** / 1423<br><sub>UD-Q4_K_XL, drafting, v1.3.1 ([#6](https://github.com/ksanislo/saguaro/issues/6))</sub> | | | | | | **72.3** / 1456<br><sub>UD-Q4_K_XL, tensor parallel</sub> |
| **1x Tesla T4** 16 GB<br><sub>256 GB RAM</sub> | **20.6** / 725<br><sub>UD-Q4_K_XL</sub> |  | | | | | | **~40** / ~840<br><sub>UD-Q4_K_XL</sub> |
| **RX 9070 XT** 16 GB<br><sub>96 GB RAM</sub> | **~40** / 524<br><sub>UD-Q4_K_XL</sub><br>**15.0** / 418<br><sub>Q8_0</sub> | **113.0**<br><sub>UD-Q4_K_XL, beta engine, one conversation, ~900-token answers: 105.0 with the built-in older MTP, 113.0 and 109.6 with Unsloth's Dec 7 MTP</sub><br>**108.6** / 4438<br><sub>UD-Q4_K_XL, drafting (built-in MTP), v1.3.2-rc1</sub> |  | **14.6** / 729<br><sub>GSQ-RCO IQ2_XS</sub> | **5.0** / 113<br><sub>Maya-S</sub> | **19.3** / 377<br><sub>Maya-S IQ2_S</sub> | **37.5** / 1806<br><sub>Maya-S, 32K ctx; the read is a 2K prompt</sub> | **~71** / ~1670<br><sub>UD-Q4_K_XL</sub> |
| **Tesla P40** 24 GB<br><sub>32 GB RAM</sub> | **17.8** / 411<br><sub>GSQ-RCO IQ3_S</sub> | **70.0** / 990<br><sub>UD-Q4_K_XL, drafting, v1.3.2-rc1</sub> | | | | | | |
| **2x Tesla P40** 24 GB<br><sub>256 GB RAM</sub> | **30.8** / 302<br><sub>Q4_K_M</sub><br>**18.1** / 339<br><sub>Q8_0</sub> | **55.0** / 704<br><sub>Q8_0, drafting, v1.3.1 ([#4](https://github.com/ksanislo/saguaro/issues/4)); 984 reading with `--prefill-pipe 500`</sub> | | | | | | |
| **2x Tesla P40** 24 GB<br><sub>200 GB RAM (an LXC container)</sub> | | | **19.5** / 179<br><sub>Maya-S24, 128K, MTP (88 % accepted), v1.3.4, both cards ([#10](https://github.com/ksanislo/saguaro/issues/10), Bg983HjPD992); 123 at 2K</sub><br>**12.2** / 155<br><sub>Maya-L, 128K, MTP (88 % accepted), v1.3.4, both cards ([#11](https://github.com/ksanislo/saguaro/issues/11), Bg983HjPD992); 97 at 2K</sub> | | | | | |
| **Apple M2 Max**<br><sub>32 GB unified memory</sub> | **10.5** / 169<br><sub>GSQ-RCO IQ3_S</sub> | **62.0** / 635<br><sub>UD-IQ3_XXS, 256K, v1.3.2</sub><br>**17.2** / 317<br><sub>UD-Q4_K_XL, experts streamed from the SSD (14.4 GB arena), drafting with the Dec 7 MTP (86 % accepted), v1.3.4-rc2</sub> | | | | | | **35.9** / 442<br><sub>UD-Q4_K_XL, 64K, drafting</sub> |

<sub>Writing: the median of three greedy 256-token answers (`./saguaro.sh --bench`). Reading: an 8K-token prompt.
Figures with ~ come from the model's own page, measured the same way. An empty cell means we have not measured that
pairing yet, not that it cannot run. With fewer cards than the model's weights need, the rest of its experts run from
RAM: that is why one or two T4s write slower than four. T4 figures are taken with the GPU clocks locked, as the
serving setup runs them. Ling-3.2-air's two cells are its own first runs: the RX 9070 XT one read a 2K prompt (not 8K)
at the 32K context its setup offered; the T4 one is Maya-S at 131072 with drafting on - `--drafting auto` (the default
again in 1.2.8) measured 25.2 with drafting off on the same cards and keeps it on. Qwen4-35B-A3B's cells fill in as each
machine's run is made, the quant, version and drafting in the cell's sub line; the one-P40 cell and the RX 9070 XT's
older entry are v1.3.2-rc1 `--bench` runs (one engine, `saguaro-qfn`, for both Qwen models), the RX 9070 XT's newer
entry a beta-engine run of ~900-token answers (one conversation, no 8K read), and the Mac's streamed entry a
v1.3.4-rc2 `--bench` run. The Dec 7 MTP is the updated MTP draft layer (blk.40) in unsloth's 2026-12-07 re-upload of
the GGUF; the built-in older MTP is the draft layer of the previous release's files. The Mac's Inkling cell, its
resident Qwen4 cell and the cells with ~ come from [METAL.md](METAL.md) and the model pages, not from a BENCHMARKS.md
row. The cells with a GitHub issue link are community runs: the reporter's machine and version, as the row and the
cell say (the 200 GB 2x P40 row: GPU0 on PCIe 3.0 x8, GPU1 on x16, no P2P between them, an AVX-only Xeon pair,
200 GB of RAM in an LXC container).</sub>

**Intel Arc B580 12 GB** (upstream Project Maya's own measurement, v1.1.90's Arc preview: Inkling 2 Mini Maya-L,
32K context, FP8 KV, oneMKL installed): **34.2** writing / **1043** reading tokens/s (1119 at 2K). No Saguaro machine
row yet: the Arc intake ships its build machinery, setup and Monitor this round, and until the engine's SYCL
kernel port lands (REPORT-u90-merge) the setup refuses `--backend intel` in one plain line before building
anything; the preview and its limits are in [INTEL_ARC.md](INTEL_ARC.md).

## Several conversations at once

On the 4x Tesla T4, Qwen3.8-Flash-Next UD-Q4_K_XL writes **37.3** tokens/s for one conversation, **61.1** for two and
**95.0** for four, counted together, with prompt reading and queueing included.

On the Apple M2 Max, Qwen4-35B-A3B UD-Q4_K_XL with its experts streamed from the SSD writes **10.8** tokens/s for one
conversation and **10.1** for two, counted together (5.2 and 5.1), with prompt reading included.

## More

- Every measured row, with its range, prompt sizes and settings: [BENCHMARKS.md](BENCHMARKS.md).
- Your own machine: `./saguaro.sh --bench`, then `./saguaro.sh --report`, and share it in a
  [GitHub issue](https://github.com/ksanislo/saguaro/issues).
