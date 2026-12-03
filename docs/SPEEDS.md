# Speeds

Measured by us, on our own machines. Each cell is **writing / reading** in tokens per second: writing an answer, then
reading a prompt. Context size is not listed because elastic memory keeps it from changing the speed.

| Machine | Qwen3.8-Flash-Next | GLM-5.3-Flash | DeepSeek-V4.1-Flash | MiniMax-M3.1-Flash | Hy4-Flash | Ling-3.2-air | Inkling 2 Mini |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **4x Tesla T4** 16 GB<br><sub>2x Xeon E5-2660 v2, 251 GB RAM</sub> | **45.4** / 953<br><sub>UD-Q4_K_XL</sub><br>**26.4** / 632<br><sub>Q8_0</sub> | **17.3** / 364<br><sub>Maya-L IQ3_S</sub> | **21.1** / 382<br><sub>GSQ-RCO IQ2_XS</sub> | **7.7** / 191<br><sub>Maya-S</sub> | **~32** / ~590<br><sub>Maya-S IQ2_S</sub> | **32.0**<br><sub>Maya-S, 131072 ctx, drafting on: 25.2 with it off</sub> | |
| **2x Tesla T4** 16 GB<br><sub>one socket pair of the same machine</sub> | **25.6** / 721<br><sub>UD-Q4_K_XL</sub> | | | | | | **72.3** / 1456<br><sub>UD-Q4_K_XL, tensor parallel</sub> |
| **1x Tesla T4** 16 GB | **20.6** / 725<br><sub>UD-Q4_K_XL</sub> | | | | | | **~40** / ~840<br><sub>UD-Q4_K_XL</sub> |
| **RX 9070 XT** 16 GB<br><sub>Ryzen 7 9800X3D, 96 GB RAM</sub> | **~40** / 524<br><sub>UD-Q4_K_XL</sub><br>**15.0** / 418<br><sub>Q8_0</sub> |  | **14.6** / 729<br><sub>GSQ-RCO IQ2_XS</sub> | **5.0** / 113<br><sub>Maya-S</sub> | **19.3** / 377<br><sub>Maya-S IQ2_S</sub> | **37.5** / 1806<br><sub>Maya-S, 32K ctx; the read is a 2K prompt</sub> | **~71** / ~1670<br><sub>UD-Q4_K_XL</sub> |
| **Tesla P40** 24 GB<br><sub>32 GB RAM</sub> | **17.8** / 411<br><sub>GSQ-RCO IQ3_S</sub> | | | | | | |
| **Apple M2 Max**<br><sub>32 GB unified memory</sub> | **10.5** / 169<br><sub>GSQ-RCO IQ3_S</sub> | | | | | | |

<sub>Writing: the median of three greedy 256-token answers (`./saguaro.sh --bench`). Reading: an 8K-token prompt.
Figures with ~ come from the model's own page, measured the same way. An empty cell means we have not measured that
pairing yet, not that it cannot run. With fewer cards than the model's weights need, the rest of its experts run from
RAM: that is why one or two T4s write slower than four. T4 figures are taken with the GPU clocks locked, as the
serving setup runs them. Ling-3.2-air's two cells are its own first runs: the RX 9070 XT one read a 2K prompt (not 8K)
at the 32K context its setup offered; the T4 one is Maya-S at 131072 with drafting on - `--drafting auto` (the default
again in 1.2.8) measured 25.2 with drafting off on the same cards and keeps it on.</sub>

**Intel Arc B580 12 GB** (upstream Project Maya's own measurement, v1.1.90's Arc preview: Inkling 2 Mini Maya-L,
32K context, FP8 KV, oneMKL installed): **34.2** writing / **1043** reading tokens/s (1119 at 2K). No Saguaro machine
row yet: the Arc intake ships its build machinery, setup and Monitor this round, and until the engine's SYCL
kernel port lands (REPORT-u90-merge) the setup refuses `--backend intel` in one plain line before building
anything; the preview and its limits are in [INTEL_ARC.md](INTEL_ARC.md).

**Inkling 2 Mini user reports from upstream v1.1.91 / v1.1.92** (writing / reading tokens/s, their machines,
their upstream builds, shared here with the intake): **4x Tesla V100-SXM2 16 GB + RTX 3060 12 GB** on one PCIe
switch, Ryzen 9 9950X, 123 GB RAM - Maya-M, 256K context, MTP: **35.9** / **497** (292 at 2K) - @pavelrzn,
#1484. **RTX 4090 24 GB**, Ryzen 9 7950X, 30 GB RAM - unsloth UD-Q4_K_XL, 256K context, FP8 KV: **251.8** /
**4695** - @atakann, #1430. **Intel Arc A770 16 GB**, Ryzen 7 5800X3D, 32 GB RAM, Arch Linux - Maya-L, 64K
context, FP8 KV, no drafting, two driver settings set by hand: **17.8** / **389** (441 at 2K) - @danexpo,
#1481, measured on upstream v1.1.91/92, whose A-series Linux tuning is part of the engine half this build
holds for the u92b re-port (the Arc line is upstream's number, not Saguaro's).

## Several conversations at once

On the 4x Tesla T4, Qwen3.8-Flash-Next UD-Q4_K_XL writes **37.3** tokens/s for one conversation, **61.1** for two and
**95.0** for four, counted together, with prompt reading and queueing included.

## More

- Every measured row, with its range, prompt sizes and settings: [BENCHMARKS.md](BENCHMARKS.md).
- Your own machine: `./saguaro.sh --bench`, then `./saguaro.sh --report`, and share it in a
  [GitHub issue](https://github.com/ksanislo/saguaro/issues).
