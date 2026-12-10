# How fast is it?

Back to the [README](../README.md).

[Measured on Saguaro](#measured-on-saguaro) is our own machines; [Reported by users](#reported-by-users) is real
machines measured by their owners on Project Maya releases, most with `./saguaro.sh --bench` (decode: three greedy
256-token answers; prefill: an 8K-token prompt unless the row says otherwise; #numbers are Project Maya issues and PRs).
Share yours: `--bench`, then `--report`, in a [GitHub issue](https://github.com/ksanislo/saguaro/issues).

## Measured on Saguaro

Our own machines on Saguaro 1.2.1 (2026-11-25) unless the row names another version (the v1.3.2-rc1 rows are 2026-12-05; the rows that say so are users'), with `./saguaro.sh --bench`: decode = three greedy 256-token answers, the median
(range); prefill = a 2K / 8K-token prompt.  `--bench` now measures the several-at-once figures too (the
several-chats table's method): for 1, 2 and 4 answers - as many as the config's places allow (`parallel`,
the engine's batch slots) - it sends that many different 2K prompts together and prints the total tok/s and
each answer's own, prompt reading and queueing included; `--bench-parallel off` skips that section of
saguaro-bench.txt.

For scripts, `--bench` also writes `saguaro-bench.json` beside the text file (schema 1): the full path of the
config it ran, the build, the medians, and every measured request as a turn record - the same fields as the
server's `GET /metrics/turns` ([USING.md, Per-turn records](USING.md#per-turn-records)), with `label` naming the
measurement (`decode 1`, `prompt 8K #2`, `parallel 4 #3`). Read figures from there, not from the text file or
the engine log's lines, whose wording changes between releases.

| Machine | Model | Decode (writing the answer) | Prefill (2K / 8K prompt) |
| --- | --- | ---: | ---: |
| **4x Tesla T4 16 GB** (PCIe 3.0 x16), 2x Xeon E5-2660 v2, 251 GB RAM | Qwen3.8-Flash-Next UD-Q4_K_XL, 1M context, MTP | **45.4 tokens/s** (44.5-45.7) | 649 / 953 tokens/s |
| same | Qwen3.8-Flash-Next Q8_0, 1M context, MTP | 26.4 tokens/s (26.4-29.8) | 418 / 632 tokens/s |
| same | GLM-5.3-Flash Maya-L IQ3_S, 1M context, MTP | 17.3 tokens/s (16.4-17.8) | 145 / 364 tokens/s |
| same (v1.2.5-dev e4bd70e19, clocks locked) | DeepSeek-V4.1-Flash-1017 GSQ-RCO IQ2_XS, 1M context, DSpark | 21.1 tokens/s (17.9-21.6) | 171 / 382 tokens/s |
| same (v1.2.5-dev e4bd70e19, clocks locked) | MiniMax-M3.1-Flash Maya-S, 262K context | 7.7 tokens/s (6.8-8.0) | 179 / 191 tokens/s |
| **2x Tesla T4 16 GB** (of the same machine) | Inkling 2 Mini UD-Q4_K_XL, tensor parallel 2, 128K context, no drafting | **72.3 tokens/s** (72.1-72.5) | 976 / 1456 tokens/s |
| **2x Tesla T4 16 GB** (one socket pair of the same machine; v1.2.5-dev e4bd70e19, clocks locked) | Qwen3.8-Flash-Next UD-Q4_K_XL, 1M context, MTP, layer split, the other experts from RAM | 25.6 tokens/s (25.4-27.1) | 459 / 721 tokens/s |
| **1x Tesla T4 16 GB** (of the same machine; v1.2.5-dev e4bd70e19, clocks locked) | Qwen3.8-Flash-Next UD-Q4_K_XL, 1M context, MTP, the other experts from RAM | 20.6 tokens/s (20.4-20.6, two runs) | 278 / 725 tokens/s |
| **2x Tesla T4 16 GB**, ECC on, Xeon Gold 6152, 252 GB RAM (a Reddit user's report, Saguaro 1.2.0) | Qwen3.8-Flash-Next CYBER-FROST-3.8 Q5_K_M, 256K context, MTP | 32.0 tokens/s (26.1-35.4) | 446 / 633 tokens/s |
| **2x Tesla P40 24 GB** (125 W cap), 2x Xeon E5-2697 v2, 256 GB RAM, Saguaro 1.2.7 ([#1](https://github.com/ksanislo/saguaro/issues/1)) | Qwen3.8-Flash-Next Q4_K_M (bartowski), 256K context, MTP, layer split 24/24 | **30.8 tokens/s** (28.7-31.8) | 244 / 302 tokens/s |
| **2x Tesla T4 16 GB**, 2x Xeon Gold 6152, 252 GB RAM, Saguaro 1.2.12 ([#2](https://github.com/ksanislo/saguaro/issues/2)) | Qwen4-35B-A3B UD-Q4_K_XL, 1M context, MTP drafting (74 % accepted), layer split 21/20, every expert in VRAM | **77.1 tokens/s** (73.0-80.4) | 1008 / 848 tokens/s |
| **2x Tesla T4 16 GB**, 2x Xeon Gold 6152, 252 GB RAM, Saguaro 1.3.1 ([#6](https://github.com/ksanislo/saguaro/issues/6)) | Qwen4-35B-A3B UD-Q4_K_XL, 1M context, MTP drafting (90 % accepted), every expert in VRAM | **97.9 tokens/s** (90.9-106.6) | 1020 / 1423 tokens/s; 1 / 2 / 4 at once 57.2 / 58.9 / 68.7 total |
| **2x Tesla P40 24 GB** (125 W cap), 2x Xeon E5-2697 v2, 200 GB RAM, Saguaro 1.3.1 ([#4](https://github.com/ksanislo/saguaro/issues/4)) | Qwen4-35B-A3B Q8_0, 1M context, MTP drafting (90 % accepted), layer split 22, every expert in VRAM, 8 at once | **55.0 tokens/s** (50.3-58.3) | 656 / 708 tokens/s (`--prefill-pipe 500`: 738 / 984); 8 at once 52.5 total; a 548K prompt read at 637 tokens/s |
| **2x Tesla P40 24 GB** (driver 580.95.05; GPU0 on PCIe 3.0 x8, GPU1 on x16, no P2P), 2x Xeon E5-2697 v2 (AVX only), 200 GB RAM in an LXC container, models on a PCIe 4.0 NVMe at 3.0, Saguaro 1.3.4 (372b3e413 + the one-line [#7](https://github.com/ksanislo/saguaro/issues/7) fix) - a community report ([#10](https://github.com/ksanislo/saguaro/issues/10), Bg983HjPD992) | GLM-5.3-Flash Maya-S24, 131072 context, MTP drafting (88 % accepted), both cards | **19.5 tokens/s** (19.1-22.1) | 123 / 179 tokens/s; the #8 workaround (`SAGUARO_GLM_ELASTIC_KV_GB=1.5`, `--vram-reserve-mib 2560`) costs nothing measurable (19.3; 121 / 179); eight 35-37K-token code reviews read ~180 tokens/s and wrote 13-16 |
| same machine, Saguaro 1.3.4 - a community report ([#11](https://github.com/ksanislo/saguaro/issues/11), Bg983HjPD992) | GLM-5.3-Flash Maya-L, 131072 context, MTP drafting (88 % accepted), both cards | **12.2 tokens/s** (11.7-13.0) | 97 / 155 tokens/s (with the #8 workaround: 11.9; 96 / 157); eight 35-37K-token code reviews read ~160-170 and wrote 10-11 |
| same machine, the layer split over both cards (layers 0-22 on GPU0, 23-42 on GPU1, `--prefill-chunk 8192`; 5,422 experts in VRAM against ~600 on one card; Saguaro 1.3.4 - a community report: [#9](https://github.com/ksanislo/saguaro/issues/9), Bg983HjPD992) | ERNIE-5.5-Flash Maya-M, 131072 context, the bench line's DSpark (33 % of drafts accepted on one card, 81 % on the split), --tp 1 | **12.9 tokens/s** | unchanged by the split: 67 tokens/s on a 35K prompt (GPU1 alone at chunk 8192: 67); decode 12-17 % over GPU0 alone (11.5 on `--bench`; ~9.3 in the reviews) and no faster than GPU1 alone (x16); `--bench`'s own prompt figures read low on the split (9 / 8, "prompt reuse seen" - [ERNIE55.md](ERNIE55.md)) |
| **Tesla P40 24 GB** (GPU0 - the x8 card of the machine above; Saguaro 1.3.4 - a community report: [#12](https://github.com/ksanislo/saguaro/issues/12), Bg983HjPD992) | ERNIE-5.5-Flash Maya-M, 131072 context, the bench line's DSpark (33 % of drafts accepted), one GPU, --tp 1 | **11.5 tokens/s** (11.2-11.8) | 76 / 63 tokens/s; a 94K-token document read at 56.7 (chunk 8192, ~28 minutes, no error); the per-card / per-chunk read table is on [ERNIE55.md](ERNIE55.md) |
| **Apple M2 Max**, 32 GB unified memory, Saguaro 1.3.2-rc4 (engine identical to 1.3.2) | Qwen4-35B-A3B UD-IQ3_XXS, 256K context, MTP drafting (89 % accepted), one engine `saguaro-qfn` (Metal) | **62.0 tokens/s** (58.2-63.7) | 619 / 635 tokens/s; 1 at once 35.6 total |
| same | Qwen3.8-Flash-Next Q8_0 (unsloth), 256K context, MTP | **18.1 tokens/s** (17.5-18.3) | 189 / 339 tokens/s |
| **RX 9070 XT 16 GB** (gfx1201, PCIe 5.0), Ryzen 7 9800X3D, 96 GB RAM | Qwen3.8-Flash-Next Q8_0, 256K context, MTP | 15.0 tokens/s (12.7-16.5) | 113 / 418 tokens/s |
| same (v1.2.5-dev 33d8e74f5) | DeepSeek-V4.1-Flash-1017 GSQ-RCO IQ2_XS, 64K context, --ssd-cache auto | 14.6 tokens/s (14.2-14.9) | 252 / 729 tokens/s |
| same (v1.2.5-dev 33d8e74f5) | MiniMax-M3.1-Flash Maya-S, 16K context | 5.0 tokens/s (4.6-6.2) | 123 / 113 tokens/s |
| same | Inkling 2 Mini, the one-T4 quant (every expert in VRAM), 32K context | **75.7 tokens/s** (75.3-78.2) | 1181 / 1129 tokens/s |
| same | Hy4-Flash Maya-S IQ2_S (Saguaro 1.2.5), one GPU, the engine's own card split | 17.3 tokens/s | 445 tokens/s reading a 20K and a 78K-token prompt |
| **RX 9070 XT 16 GB** (gfx1201), Ryzen 7 9800X3D, 92 GB RAM, Saguaro v1.3.2-rc1 | Qwen4-35B-A3B UD-Q4_K_XL, 1M context, int8 K/V, MTP drafting (Lamina, 89 % accepted), one GPU | **108.6 tokens/s** (105.8-122.4) | 2273 / 4438 tokens/s; 1 / 2 at once 75.3 / 78.0 total |
| **Tesla P40 24 GB** (Pascal), Ryzen 5 3600, 31 GB RAM, Saguaro v1.3.2-rc1 | Qwen4-35B-A3B UD-Q4_K_XL, 1M context, int8 K/V, MTP drafting (Lamina, 88 % accepted), one GPU | **70.0 tokens/s** (63.4-75.8) | 857 / 990 tokens/s; 1 at once 42.8 |
| **Tesla P40 24 GB** (Pascal, PCIe 3.0), 32 GB RAM | Qwen3.8-Flash-Next GSQ-RCO IQ3_S, 256K context, MTP | 17.8 tokens/s (14.1-20.4) | 228 / 411 tokens/s |
| **Apple M2 Max, 32 GB unified memory** (Metal), Saguaro 1.2.4 | Qwen3.8-Flash-Next GSQ-RCO IQ3_S, 256K context, no drafting | 10.5 tokens/s (9.5-10.9) | 162 / 169 tokens/s |

Several chats at once on the 4x Tesla T4 machine: total tokens/s while 1, 2 and 4 chats each write about 400 tokens on a similar
question (our own measurement, prompt reading and queueing included, so one chat reads lower than `--bench`):

| Model | 1 chat | 2 chats | 4 chats |
| --- | ---: | ---: | ---: |
| Qwen3.8-Flash-Next UD-Q4_K_XL | 37.3 | 61.1 | **95.0** |
| Qwen3.8-Flash-Next Q8_0 | 28.3 | 43.5 | 72.0 |
| GLM-5.3-Flash Maya-L IQ3_S | 15.4 | 20.6 | 29.9 |

## Reported by users

These rows were measured by their owners on Project Maya releases, not by us.

<details><summary><b>GLM-5.3-Flash speed benchmarks</b></summary>

| Machine | Model | Decode (writing the answer) | Prefill (reading your prompt) | Release | By |
| --- | --- | ---: | ---: | --- | --- |
| **2x RTX 5090 32 GB + RTX 4090 48 GB** (PCIe 5.0 x8, 5.0 x8, 4.0 x4), Core i7-13700K, 188 GB RAM | Maya-S / Maya-M-Derisked (DFlash2), 32K context | **148.6 / 123.4 tokens/s** | 2605 / 2341 tokens/s | v1.1.26 | @prismaillya17 (#498) |
| **2x H100 80 GB** (PCIe 5.0), Xeon Platinum 8488C, 504 GB RAM | Maya-L / Maya-M-Derisked, 1M context | **122.4 / 123.7 tokens/s** | 2099 / 1986 tokens/s | v1.1.11 | @Molyleaf (#258, #259) |
| **4x RTX 4090 24 GB** (PCIe 4.0 x16), Xeon w7-3445, 62 GB RAM | Maya-S24 | **118 tokens/s** | 4129 tokens/s | v1.0.31 | @0xPreDa (#89) |
| **8x RTX 3090 24 GB** (PCIe 4.0, six x16 and two x8), EPYC 7402P, 126 GB RAM | EXL3-4.05bpw (DFlash2), 1M context | **117.4 tokens/s** | 1470 tokens/s | v1.1.15 | @MarkMakers (#414) |
| **4x RTX 3090 24 GB** | Maya-S24 / Maya-M (DFlash2), 256K context | **100.8 / 86.5 tokens/s** | 979 / 907 tokens/s | v1.1.19 | @Whamp (#349) |
| **2x A100 80 GB** (PCIe 4.0 x16), EPYC 7742 (a VM, 25 threads), 161 GB RAM | Maya-M, 128K context | **91.9 tokens/s** | - | v1.1.19 | @driona-will-fluff (#326) |
| **RTX PRO 6000 Blackwell 96 GB**, Ryzen 7 9800X3D, 61 GB RAM | Maya-M, 256K context | **81.0 tokens/s** | 3102 tokens/s | v1.1.7 | @yundddd (#172) |
| **4x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon E5-2630 v4, 126-504 GB RAM, SATA SSD | Maya-S / Maya-M / Maya-L, 32K context | **69.7 / 67.2 / 43.3 tokens/s** | 730 / 713 / 627 tokens/s | v1.1.36 | @HansStrupat (#327, #340, #653) |
| **6x Tesla V100-SXM2 16 GB** (IBM AC922: 2x POWER9, 183 GB RAM, PCIe 3.0 x2 each), RHEL 8 | Maya-S24, 1M context | 69.6 tokens/s | 692 tokens/s (464 at 2K) | v1.1.46 + #753 | @jefflaichunyin (#754) |
| **4x Tesla V100-SXM2 32 GB** (NVLink 2.0) | Maya-S, 32K context | 68.4 tokens/s | 549 tokens/s | v1.1.18 | @jeremiahlangner (#333) |
| **4x Tesla V100-SXM2 16 GB**, Xeon E5-2643 v4, 63 GB RAM | Maya-XS, 128K context | 64.0 tokens/s (after `--calibrate`) | 596 tokens/s | v1.1.63 | @atollerus-tm (#997) |
| **1x H100 80 GB** (PCIe 5.0 x16), Xeon Platinum 8488C, 504 GB RAM | Maya-M-Derisked, 1M context | 61.4 tokens/s | 2014 tokens/s | v1.1.15 | @Molyleaf (#260) |
| **2x NVIDIA CMP 170HX 64 GB** (PCIe Gen2 x4 each), 2x Xeon E5-2690 v4, 91 GB RAM | Maya-M, every expert in VRAM | 61.3 tokens/s | 514 tokens/s | v1.0.6 | @ZackO2o (#22) |
| **2x RTX A6000 48 GB** (PCIe 4.0 x8), Core i9-13900K, 128 GB RAM, SATA SSD | Maya-S / Maya-M / Maya-L, 131K-token prompts | 60.7 / 50.9 / 32.1 tokens/s | 1726 / 1629 / 1298 tokens/s (131K) | v1.1.20 | @everson (#371) |
| **4x RTX 4090 24 GB** (PCIe 4.0 x16), Xeon Platinum 8380, 251 GB RAM, SATA SSD | Maya-L, 1M context | **60.6 tokens/s** | 1458 tokens/s (654 at 2K) | v1.1.57 | @oscarlius (#938) |
| **4x AMD Instinct MI100 32 GB** (gfx908, PCIe 4.0 x16 each), EPYC 7402, 252 GB RAM | Maya-S24, 256K context | 58.5 tokens/s | 493 tokens/s (455 at 2K) | v1.1.12 | @nsaxploit (#229) |
| **2x RX 7900 XTX 24 GB** (PCIe 4.0 x4 each) + **Radeon 8060S** helper (Ryzen AI Max+ 395, 128 GB) | Maya-M, up to 512K context | 56.0 tokens/s (50.1 after a 456K-token prompt) | 907 tokens/s (114K) | v1.1.25 + #454-#457 | @pepuscz (#458) |
| **2x RTX 5880 Ada 45 GB** (PCIe 4.0 x16), Xeon Gold 5420+, 393 GB RAM | Maya-L, 256K context | 54.5 tokens/s | 1401 tokens/s | v1.1.4 | @vjsyong (#149) |
| **2x NVIDIA CMP 170HX 40 GB** (PCIe Gen2 x16 each), Xeon w3-2423, 128 GB DDR5 | Maya-S, 128K context | 54.3 tokens/s | 831 tokens/s | v1.1.15 | @nvsofts (#263) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x16, NVLink, power-capped at 252 W), Threadripper PRO 3975WX, 512 GB RAM | Maya-M / Maya-L, 128K context | 54.1 / 40.3 tokens/s | 936 / 850 tokens/s | v1.1.23 | @ksim63-gif (#404) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x16, power-capped at 225 W), Threadripper 3970X, 128 GB RAM | Maya-S24 | 53.0 tokens/s | 885 tokens/s | v1.1.2 | @briepala (#135) |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon E5-2696 v3, 128 GB DDR3L, Windows 10 | Maya-S, 128K context | 52.9 tokens/s | 616 tokens/s | v1.1.20 | @noahark (#346) |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-L, 512K context | 48.8 tokens/s | 3810 tokens/s | v1.1.43 | @Andrey0710 (#730) |
| **4x Tesla V100 32 GB** (PCIe 3.0 x16), 24 CPU cores, a 100 GiB RAM limit | Maya-L, 32K context | 48.3 tokens/s (after `--calibrate`) | 499 tokens/s | v1.1.3 | @areslp ([#130](https://github.com/mw00/project-maya/issues/130)) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201), Core i5-13500, 96 GB DDR5 | Maya-S, 128K context | 45.2 tokens/s | 848 tokens/s | v1.1.57 | @rim-jaynor (#942) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201, PCIe 4.0 x16 each, 240 W), EPYC 7313, 256 GB RAM | Maya-M-Derisked, 256K context | 44.4 tokens/s | 703 tokens/s | v1.1.28 | @knoodrake (#509) |
| **4x RTX 3090 24 GB** (PCIe 4.0 x8 behind one switch), Xeon Platinum 8260M, 376 GB RAM | Maya-L, 1M context | 44.2 tokens/s (tuned) | 698 tokens/s | v1.1.17 | @foureight84 (#302) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201, PCIe 4.0 x8 each), Ryzen 5 3600, 64 GB RAM | Maya-S24 / Maya-M-Derisked, 256K context | 44.1 / 24.9 tokens/s | 704 / 617 tokens/s | v1.1.20 | @gegnep (#395) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x16, power-capped at 250 W), EPYC 7452, 256 GB RAM | Maya-M / Maya-L, 128K context | 44.0 / 30.2 tokens/s | 860 / 801 tokens/s | v1.1.4 | @orochifj (#165) |
| **8x AMD Instinct MI50 32 GB** (gfx906, PCIe), EPYC 7K62, 112 GB RAM | Maya-L, 128K context | 43.3 tokens/s | 288 tokens/s | v1.1.52 | @abluesheep (#830) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x8 each), Ryzen 7 5800X3D, 126 GB RAM, NVMe | Maya-S24, 256K context | 42.9 tokens/s | 879 tokens/s (411 at 2K) | v1.1.25 | @drrck82 (#169) |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-L, a coding-agent session grown from 265K to 482K tokens | 42.4 tokens/s (median of 51 answers) | - | v1.1.53 | @Andrey0710 (#873) |
| **2x RTX 4090 24 GB** (PCIe 3.0 + 4.0 x16), 2x Xeon Silver 4309Y, 188 GB RAM | Maya-S24 | 40.5 tokens/s | 1271 tokens/s | v1.1.0 | @fuad00 (#122) |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 4.0 x16), Ryzen 5 5600, 92 GB DDR4 | Maya-L, 1M context | 39.6 tokens/s | 2708 tokens/s (3246 warm) | v1.1.28 | @QueTensors (#532) |
| **4x Tesla T10 15 GB** (PCIe 3.0 x16), Xeon E5-2680 v4, 63 GB RAM | Maya-S24, 100K context | 38.4 tokens/s | 393 tokens/s | v1.1.16 | @zeallag (#291) |
| **RTX 5090 32 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 96 GB DDR5, Windows 11 | Maya-XS, 64K context, tuned | 36.8 tokens/s | 2884 tokens/s (1608 at 2K) | v1.1.74 | @ahostbr (#1177) |
| **2x Tesla V100 32 GB** (PCIe 3.0 x16 each, power-capped at 150 W), EPYC 7V12, 256 GB DDR4-3200 | Maya-L, 128K context | 34.9 tokens/s (after `--calibrate`) | 589 tokens/s | v1.1.52 | @scranst (#939) |
| **2x Tesla V100 32 GB** (PCIe 3.0 x8 each), Ryzen 9 7945HX3D, 96 GB RAM | Maya-M / Maya-L | 33.8 / 13.3 tokens/s | 490 / 372 tokens/s | v1.1.11 | @nkhaooat (#208) |
| **RTX 3090 24 GB + RTX 3060 12 GB** (PCIe 4.0 x16), EPYC 7702P (8-channel DDR4), 141 GB RAM (a VM) | Maya-M, 128K context | 33.7 tokens/s | 682 tokens/s | v1.1.4 | @erikash (#157) |
| **2x RX 9070 16 GB** (gfx1201, PCIe x8 each), Ryzen 9 9950X, 89 GB RAM | Maya-S24, 128K context, tuned | 33.0 tokens/s | 562 tokens/s | v1.1.56 | @bob-u (#934) |
| **AMD Radeon 8065S** (Ryzen AI Max+ PRO 495, 192 GB, 160 GB of it for the GPU), Windows 11 | Maya-S, 32K context | 31.5 tokens/s | 342 tokens/s | v1.1.37 | @tobitege (#663) |
| **RTX 5090 32 GB**, Ryzen 9 7950X, 96 GB DDR5 | Maya-M | 30+ tokens/s | ~2000 tokens/s | before v1.0.30 | @siganos (#43) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x16, NVLink), Threadripper PRO 3955WX, 247 GB RAM | EXL3-3.05bpw, 128K context | 29.2 tokens/s | - | v1.1.9 | @catonooka (#187) |
| **2x Tesla P40 24 GB** (Pascal, PCIe 3.0 x16), EPYC 7302P (a VM), 184 GB RAM | Maya-S24 / Maya-L | 28.0 / 16.9 tokens/s | 202 / 194 tokens/s | v1.1.11 + #214 | @Jw88888 (#212) |
| **RX 7900 XTX 24 GB + Radeon 8060S** helper (Ryzen AI Max+ 395, 128 GB) | Maya-S24, 114K-token prompts | 27.5 tokens/s | 836 tokens/s (114K) | v1.1.17 | @pepuscz (#311) |
| **1x RTX 3090 24 GB** (PCIe 4.0 x16), EPYC 7702P (8-channel DDR4), 141 GB RAM (a VM) | Maya-M, 128K context | 27.0 tokens/s | 1069 tokens/s | v1.1.4 | @erikash (#157) |
| **RTX 4080 SUPER 32 GB** (a 32 GB modded card), Threadripper 3970X, 157 GB RAM, SATA SSD | Maya-S24, 262K context | 26.7 tokens/s | 1552 tokens/s | v1.1.11 | @Micro-ATP (#200) |
| **3x Tesla V100 16 GB** (PCIe 3.0 x16), 2x Xeon E5-2690 v4, 62 GB RAM | Maya-S, 128K context | 26.6 tokens/s | 497 tokens/s | v1.1.11 | @saatvik-viniak (#211) |
| **4x RTX 3080 20 GB**, 64 GB DDR4 | Maya-M, 512K context | 26.3 tokens/s (a day of use) | - | v1.0.33 | @CoolJohn-lab (#104) |
| **1x RTX 3090 24 GB** (power-capped at 225 W), Threadripper 3970X, 128 GB RAM | Maya-S24 | 26.0 tokens/s | 913 tokens/s | v1.1.2 | @briepala (#135) |
| **1x L40S 48 GB** (vGPU), Xeon Platinum 8580 (a VM, 32 vCPUs), 504 GB RAM | UD-Q4_K_XL / UD-Q5_K_XL / Q8_0, 512K context | 26.0 / 22.3 / 17.8 tokens/s | 1987 / 1877 / 1750 tokens/s (185K) | v1.1.32 | @talisp (#577) |
| **RTX 4090 24 GB** (PCIe 4.0 x16), 2x Xeon Silver 4310, 251 GB RAM | Maya-S24, 32K context | 25.7 tokens/s | 1963 tokens/s | v1.1.24 | @oscarlius (#420) |
| **RTX PRO 4000 Blackwell 24 GB**, Core i9-13900K, 128 GB DDR5 | Maya-S24 | 24.7 tokens/s | 1146 tokens/s | v1.1.7 | @morrisfamily (#174) |
| **2x Tesla V100 16 GB** (PCIe 3.0 x16), 2x Xeon E5-2696 v4, 128 GB DDR3-1866 | Maya-M, 256K context | 24.6 tokens/s (normal sampling) | 1092 tokens/s (12K) | v1.1.49 | @c200762620-max (#790) |
| **RTX 5090 32 GB** (PCIe 5.0 x16), Core i9-13900K, 64 GB RAM, Windows 11 | Maya-S, 128K context | 23.0 tokens/s | 2173 tokens/s | v1.1.3 | @gianbing (#139) |
| **4x Tesla T4 16 GB**, Xeon E5-2660 v2, 220 GB RAM | Maya-S | 22.6 tokens/s | 416 tokens/s | v1.0.16 | @ksanislo (#36) |
| **2x RTX 2080 Ti 22 GB** (modded, NVLink, PCIe 3.0 x16, 250 W), Xeon E5-2686 v4, 247 GB RAM, SATA SSD | Maya-M, 1M context | 22.0 tokens/s | 533 tokens/s | v1.1.36 | @blackxwhite88 (#675) |
| **Radeon AI PRO R9700 32 GB** (gfx1201), Core i5-14400F, 128 GB RAM | Maya-S | 21.4 tokens/s | - | v1.1.12 | @potatopote-debug (#213) |
| **1x NVIDIA CMP 170HX 64 GB** (PCIe Gen2 x16), Core i7-9700K, 32 GB RAM | Maya-S24, 32K context | 20.6 tokens/s | 797 tokens/s | v1.1.8 | @Kanorin-chan (#281) |
| **2x Quadro RTX 5000 16 GB** (Turing, PCIe 3.0 x16 each, 200 W), Xeon W-2133, 94 GB RAM | Maya-S, 128K context | 18.8 tokens/s | 494 tokens/s | v1.1.39 | @arpleasa (#707) |
| **AMD Radeon 8060S** (Ryzen AI Max+ 395, 128 GB, 96 GB of it for the GPU), Windows 11 | Maya-S | 18.3 tokens/s | 320 tokens/s | v1.0.30 | @LIN-LAB-AI (#102) |
| **RTX 3090 Ti 24 GB** (PCIe 3.0 x16, a VM), EPYC 7302P, 240 GB RAM | Maya-L, 32K context | 18.2 tokens/s (tuned, #177) | 791 tokens/s | v1.1.7 | @Jw88888 (#177) |
| **3x Tesla P100 16 GB** (Pascal; PCIe 3.0 x8, 3.0 x8, 2.0 x4), Ryzen 5 2600, 64 GB RAM | Maya-S24, 64K context | 17.9 tokens/s | 105 tokens/s | v1.1.28 + #479 | @maxlawrie (#504) |
| **2x RX 6800 16 GB** (gfx1030, PCIe 3.0 x16 each), Core i9-7980XE, 256 GB DDR4-2666 | Maya-L, 1M context | 16.7 tokens/s | 195 tokens/s | v1.1.56 | @digitalhomesteader (#895) |
| **RTX 4090 24 GB**, Ryzen 7 9700X, 64 GB RAM | Maya-S24, 32K context | 16.6 tokens/s | 1320 tokens/s | before v1.1.17 | @MagikEh (#274) |
| **RTX 5070 12 GB** (PCIe 4.0 x16), EPYC 7302 (4-channel DDR4), 126 GB RAM | Maya-S24, 64K context | 16.6 tokens/s | 323 tokens/s | v1.1.45 | @hugou74130 (#755) |
| **NVIDIA DGX Spark** (GB10, 121 GB unified memory) | Maya-S, 128K context | 16.5 tokens/s | ~730 tokens/s (6K prompt) | v1.1.15 | @ericoh88 (#282) |
| **RTX 4090 24 GB**, Ryzen 9 9950X3D, 192 GB DDR5, Windows 11 | Maya-L, 128K context | 16.4 tokens/s | 1371 tokens/s | v1.0.24 | @npc97 (#63) |
| **Radeon AI PRO R9700 32 GB** (gfx1201, in a KVM VM), Ryzen 9 7900 (20 vCPU), 128 GB RAM | Maya-M, 256K context | 15.6 tokens/s | 404 tokens/s (369 at 2K) | v1.1.70 | @paq85 (#1093) |
| **RTX A4000 16 GB** (power-capped at 110 W), Core i7-14700, 64 GB DDR5-5600 | Maya-XS, 256K context, a real coding session | 15.2 tokens/s (15.6 at 32K) | 573 tokens/s (21K-token prompt) | v1.1.64 | @kai-r (#999) |
| **RTX 5090 Laptop 24 GB**, Core Ultra 9 275HX, 64 GB RAM, Windows 11 (a laptop) | Maya-S24 | 14.5 tokens/s | 994 tokens/s | v1.0.30 | @klvnblst (#67) |
| **2x RTX 4060 Ti 16 GB** (PCIe 3.0 x8 each), Core i7-10700K, 128 GB DDR4, SATA SSD | UD-IQ3_XXS, 128K context | 13.0 tokens/s | 385 tokens/s | v1.1.42 | @oisee (#723) |

</details>

<details><summary><b>DeepSeek-V4.1-Flash speed benchmarks</b></summary>

| Machine | Model | Decode (writing the answer) | Prefill (reading your prompt) | Release | By |
| --- | --- | ---: | ---: | --- | --- |
| **8x RTX 5090 32 GB**, Xeon Gold 6530, 1 TB RAM | Maya-S, 512K context, `--parallel 4` | **184.2 tokens/s** | 2510 tokens/s | v1.1.34 | @etevrfed34-commits (#585) |
| **10x RTX 3090 24 GB** (tensor parallel 2, PCIe 4.0 x4 each, 200 W), Xeon (24 threads), 64 GB RAM | EXL3 2.9 bpw, 1M context | **97.0 tokens/s** | 2390 tokens/s (128K) | v1.1.28 | @DoktorMincs (#494) |
| **4x RTX 4090 24 GB** (350 W each), EPYC 7702, 252 GB RAM | Maya-S, 256K context, DSpark | 89.8 tokens/s | 1101 tokens/s (523 at 2K) | v1.1.74 | @morlz (#1096) |
| **RTX 6000D 85 GB** (PCIe 5.0 x16), Threadripper PRO 9965WX, 251 GB RAM | EXL3 2.9 bpw, 512K context | **89.3 tokens/s** | 1687 tokens/s (2836 at 33K) | v1.1.25 | @Ross-Yang-94 (#423) |
| **1x RTX 4090 48 GB** (PCIe 4.0 x16), EPYC 9B14, 283 GB RAM | Maya-S, 256K context | 87.9 tokens/s | 1414 tokens/s (450 at 2K) | v1.1.65 | @wangminle (#1021) |
| **2x A100-SXM4 80 GB**, Xeon Platinum 8360Y, 1 TB RAM | Maya-S, 1M context | **87.4 tokens/s** | 2084 tokens/s | v1.1.34 | @SunYong0821 (#445, #594) |
| **5x RTX 4090 24 GB** (300 W each), EPYC 7763, 504 GB RAM | Maya-S, 256K context, DSpark | 84.1 tokens/s | 1013 tokens/s (446 at 2K) | v1.1.74 | @morlz (#1096) |
| **2x RX 7900 XTX 24 GB** (tensor parallel 2, PCIe 4.0 x4 each) + **Radeon 8060S** helper (Ryzen AI Max+ 395, 128 GB), the model on a USB4 NVMe | Maya-XS (v2), 512K context, `SAGUARO_DS4_INDEX_TC=1` | **82.5 tokens/s** | 1587 tokens/s (130K; 663 at 8K) | v1.1.50 + #801 | @pepuscz (#797) |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-S, 256K context | 72.3 tokens/s | 1757 tokens/s | v1.1.43 | @Andrey0710 (#737) |
| **2x RX 7900 XTX 24 GB** (tensor parallel 2, PCIe 4.0 x4 each) + **Radeon 8060S** helper (Ryzen AI Max+ 395, 128 GB), the model on a USB4 NVMe | turboderp EXL3 2.25 bpw, 1M context, DSpark | 69.4 tokens/s | 1801 tokens/s (120K; 932 at 8K) | v1.1.56 + #867, #904, #945, #967, #968 | @pepuscz (#969) |
| **2x RTX PRO 5000 Blackwell 72 GB**, Ryzen 9 9950X3D, 249 GB DDR5 | Maya-S, 512K context | 68-71 tokens/s (prose), up to 162 (code), tuned | ~3700 tokens/s (42K) | v1.1.28 | @realsquall1980-art (#424) |
| **4x RTX 4090 24 GB** (PCIe 4.0 x16), 2x Xeon Platinum 8380, 251 GB RAM, SATA SSD | Maya-S, 256K context | **67.5 tokens/s** | 1087 tokens/s (400 at 2K) | v1.1.51 | @oscarlius |
| **1x A100-SXM4 80 GB**, Xeon Platinum 8360Y, 1 TB RAM | Maya-S, 1M context | 60.2 tokens/s | 241 tokens/s | v1.1.34 | @SunYong0821 (#594) |
| **2x NVIDIA CMP 170HX 64 GB**, EPYC 7R13, 512 GB RAM | Maya-S, 1M context | 57.4 tokens/s | 360 tokens/s (117 at 2K) | v1.1.58 | @uris-code1 (#961) |
| **4x AMD Instinct MI100 32 GB** (gfx908, PCIe 4.0 x16 each), EPYC 7402, 252 GB RAM | Maya-XS, 32K context | 51.8 tokens/s | 172 tokens/s | v1.1.22 | @nsaxploit (#396) |
| **4x RTX 3090 24 GB** (PCIe 3.0, SM clocks capped at 1500 MHz), Threadripper 1950X, 126 GB RAM | Maya-S, 256K context | 50-53 tokens/s (code), 40-43 (prose) | 947 tokens/s (10K), 1954 (90K) | v1.1.26 | @mgabor3141 (#448) |
| **2x NVIDIA A40 48 GB** (PCIe 4.0 x16), 2x Xeon Gold 6330, 256 GB RAM, Windows Server 2022 | Maya-S, 256K context | 48.9 tokens/s (tuned) | ~660 tokens/s (3K) | v1.1.28 | @yjyz1011 (#508) |
| **2x RX 7900 XTX 24 GB** (tensor parallel 2, PCIe 4.0 x4 each) + **Radeon 8060S** helper (Ryzen AI Max+ 395, 128 GB), the model on a USB4 NVMe | turboderp EXL3 2.25 bpw, 1M context, DSpark | 48.6 tokens/s | 650 tokens/s (8K) | v1.1.56 | @pepuscz (#905) |
| **2x RTX PRO 6000 Blackwell 96 GB** (tensor parallel 2, PCIe 5.0), Core Ultra 7 270K Plus, 188 GB DDR5 | UD-Q8_K_XL, 1M context, DSpark | 48.3 tokens/s | 1245 tokens/s (3360 at 48K) | v1.1.51 | @markrussi (#819) |
| **RTX 5090 32 GB** (600 W, PCIe 5.0 x16) + **2x RTX 3090 24 GB** (about 297 W each, flat 787 mV curve), Threadripper PRO 9965WX (overclocked, 5.4 GHz on all cores), 255 GB DDR5-6400, Windows 11 | UD-Q3_K_XL, 384K context, DSpark | 47.2 tokens/s | 566 tokens/s (8K) | v1.1.76 | @kyle-see (#1242) |
| **RTX 4090 24 GB** (PCIe 4.0 x8), Ryzen 9 9950X3D, 192 GB DDR5 | Maya-XS, 64K context | 44.1 tokens/s | 539 tokens/s | v1.1.27 | @naeq (#503) |
| **4x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon E5-2630 v4, 504 GB RAM | Maya-S / UD-Q4_K_XL / UD-Q8_K_XL, 64K context | 44.0 / 28.6 / 29.7 tokens/s | 592 / 236 / 233 tokens/s | v1.1.49 | @HansStrupat (#785) |
| **2x RTX 4090 D 48 GB** (300 W each, PCIe 4.0 x16), EPYC 7452, 512 GB RAM | EXL3 2.9 bpw, 256K context, DSpark | 43.7 tokens/s | 1236 tokens/s (669 at 2K) | v1.1.76 | @handmade0octopus (#1006) |
| **RX 7900 XTX 24 GB** (PCIe 4.0 x4) + **Radeon 8060S** helper (Ryzen AI Max+ 395, 128 GB), the model on a USB4 NVMe | turboderp EXL3 2.25 bpw, 1M context, DSpark | 43.3 tokens/s | 371 tokens/s (8K) | v1.1.56 | @pepuscz (#908) |
| **1x L40S 48 GB** (vGPU), Xeon Platinum 8580 (a VM, 32 vCPUs), 504 GB RAM | UD-Q8_K_XL, 256K context | 43.2 tokens/s | 1862 tokens/s (174K) | v1.1.32 | @talisp (#577) |
| **AMD Radeon 8065S** (Ryzen AI Max+ PRO 495, 192 GB, 160 GB of it for the GPU), Windows 11 | orcarouter abliterated Mix-128G, 256K context, DSpark | 43.2 tokens/s | 453 tokens/s | v1.1.37 | @tobitege (#663) |
| **2x RX 7900 XTX 24 GB** (tensor parallel 2, PCIe 4.0 x4 each) + **Radeon 8060S** helper (Ryzen AI Max+ 395, 128 GB), the model on a USB4 NVMe | Maya-S, 512K context, `SAGUARO_DS4_INDEX_TC=1` | 41.7 tokens/s (49.4 after a 130K-token prompt, cached) | 1378 tokens/s (130K; 478 at 8K) | v1.1.48 + #801 | @pepuscz (#797) |
| **4x RTX 3090 24 GB** (PCIe 4.0 x16), Threadripper PRO 3975WX, 502 GB RAM | UD-Q8_K_XL, 256K context | 37.1 tokens/s | 596 tokens/s | v1.1.50 | @bandito1 (#766) |
| **4x RX 7900 XT 20 GB** (gfx1100, `--tp 4`, tuned), 2x Xeon E5-2699C v4 (a Dell T7910), 1 TB DDR4-2400 | UD-Q4_K_XL | 35.0 tokens/s | - | v1.1.32 | @Cass67 (#566) |
| **2x Radeon AI PRO R9700 32 GB** (gfx1201, PCIe 3.0 x16 each), Xeon E5-2690 v4, 126 GB RAM | Maya-XS, 256K context | 34.0 tokens/s | 444 tokens/s | v1.1.55 | @imaginitivename (#890) |
| **2x RTX 3090 24 GB** (PCIe 4.0 x8, 270 W), Core Ultra 7 265K, 192 GB DDR5 | Maya-S, 1M context, tuned | 33.3 tokens/s | 467 tokens/s | v1.1.35 | @Jellepepe (#614) |
| **2x RX 7900 XTX 24 GB** (tensor parallel 2, PCIe 4.0 x4 each) + **Radeon 8060S** helper (Ryzen AI Max+ 395, 128 GB), the model on the internal NVMe | LibertAIDAI EXL3 2.9 bpw, 1M context, DSpark | 32.6 tokens/s | 1455 tokens/s (160K; 376 at 8K) | v1.1.56 + #867, #904, #945, #967, #968 | @pepuscz (#987) |
| **2x Tesla V100 16 GB** (PCIe 3.0 x16), 2x Xeon E5-2696 v4, 128 GB DDR3-1866 | Maya-XS (v2), 256K context, DSpark | 32.0 tokens/s | 420 tokens/s | v1.1.51 | @c200762620-max (#815) |
| **Tesla V100 32 GB** (PCIe 3.0 x16, power-capped at 150 W), Xeon E5-2680 v4, 128 GB DDR4-2400 | Maya-XS (v2) | 24.5 tokens/s | 510 tokens/s after `--calibrate` (355 before) | v1.1.61 | @wairentiun (#978) |
| **Radeon AI PRO R9700 32 GB** (gfx1201, in a Proxmox VM), Ryzen 9 7900 (20 vCPU), 126 GB RAM | Maya-XS (v2), 256K context | 23.9 tokens/s | 686 tokens/s (255 at 2K) | v1.1.65 | @paq85 (#1010) |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16), 2x Xeon E5-2696 v3, 128 GB DDR3L, Windows 10 | Maya-S, 64K context | 23-26 tokens/s (long answers) | 377 tokens/s | v1.1.26 | @noahark (#450) |
| **2x RTX 2080 Ti 22 GB** (modded, PCIe 3.0 x16, power-capped at 250 W), 2x Xeon E5-2696 v4, 94 GB RAM | Maya-XS, 128K context | 23.1 tokens/s | 317 tokens/s | v1.1.36 | @NorwinYu (#659) |
| **2x RTX 4090 24 GB** (PCIe 3.0 + 4.0 x16), 2x Xeon Silver 4309Y, 188 GB RAM | Maya-XS, 64K context | 21.5 tokens/s | 573 tokens/s | v1.1.22 | @fuad00 (#393) |
| **RTX 4000 Ada 20 GB**, Xeon w7-3455, 255 GB DDR5, Windows 11 | Maya-XS, 256K context | 21.1 tokens/s | 518 tokens/s (20K) | v1.1.29 | @pietroMastro92 (#534) |
| **2x Tesla V100 32 GB** (PCIe 3.0 x8 each), Ryzen 9 5900XT, 128 GB DDR4-3200 | Maya-S, 64K context | 20.8 tokens/s | 344 tokens/s | v1.1.34 | @pirosap (#586) |
| **RX 7900 XTX 24 GB** (gfx1100, PCIe 4.0 x16), Core i7-14700KF, 63 GB RAM, ROCm 10.2 | Maya-XS, 64K context, DSpark | 18.4 tokens/s | 395 tokens/s (146 at 2K) | v1.1.46 | @Cayaf89 ([#757](https://github.com/mw00/project-maya/issues/757)) |

</details>

<details><summary><b>MiniMax-M3.1-Flash speed benchmarks</b></summary>

| Machine | Model | Decode (writing the answer) | Prefill (reading your prompt) | Release | By |
| --- | --- | ---: | ---: | --- | --- |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-XS, 256K context, DSpark, refusal ablation on | **78.4 tokens/s** | 1186 tokens/s (1332 at 2K) | v1.1.64 | @Andrey0710 (#1005) |
| **RTX PRO 6000 Blackwell 96 GB** (PCIe 5.0 x16), Ryzen 9 9950X3D, 253 GB RAM, Windows 11 | Maya-S, 256K context, DSpark | **48.6 tokens/s** | 757 tokens/s | v1.1.43 | @Andrey0710 (#738) |
| **RTX 3090 24 GB + 8x RTX 5060 Ti 16 GB** (PCIe 3.0 x8 each), 183 GB RAM | EXL3 3.5 bpw, tensor parallel 4 + DSpark, 8K context | 38.2 tokens/s (code), 32.4 (prose) | - | v1.1.27 + #477 | @needmorevram (#477) |
| **1x L40S 48 GB** (vGPU), Xeon Platinum 8580 (a VM, 32 vCPUs), 504 GB RAM | Maya-S / EXL3 3.55 bpw, 256K context | 23.4 / 16.7 tokens/s | 332 / 273 tokens/s (158K) | v1.1.32 | @talisp (#577) |
| **2x RTX 3090 24 GB** (power-capped at 230 W), EPYC 7543 (a VM, 32 vCPUs), 224 GB RAM | Maya-S, 200K context, DSpark | 22.0 tokens/s (code), 18.4 (prose) | 163 tokens/s (10K) | v1.1.30 | @noonghunna (#549) |
| **AMD Radeon 8065S** (Ryzen AI Max+ PRO 495, 192 GB, 160 GB of it for the GPU), Windows 11 | Maya-S, 128K context, DSpark | 21.0 tokens/s | 139 tokens/s | v1.1.37 | @tobitege (#663) |
| **2x Tesla V100 16 GB** (PCIe 3.0 x16), 2x Xeon E5-2696 v4, 128 GB DDR3-1866 | Maya-XS, 256K context, DSpark | 14.5 tokens/s | 254 tokens/s | v1.1.51 | @c200762620-max (#816) |

</details>

<details><summary><b>Hy4-Flash speed benchmarks</b></summary>

| Machine | Model | Decode (writing the answer) | Prefill (reading your prompt) | Release | By |
| --- | --- | ---: | ---: | --- | --- |
| **3x Tesla V100 32 GB** (PCIe 3.0 x16 each), 2x Xeon Gold 6138, 183 GB RAM | Maya-XS / Maya-S, 32K context, MTP drafting | **88.7 / 84.2 tokens/s** | 1607 / 1566 tokens/s | v1.1.68 | Project Maya's maintainer |
| **3x RX 7900 XTX 24 GB** (PCIe 3.0 x8/x16/x8), i9-10980XE, 188 GB DDR4, Linux | Maya-S, 32K context, tensor parallel over 3 GPUs | 43.9-48.2 tokens/s | 1053 tokens/s | v1.1.68 | @Antero128 (#1055) |
| **RTX 5090 32 GB** (PCIe 5.0 x16) + **RTX 4090 24 GB** (PCIe 4.0 x4 riser), Core i7-13700K, 153 GB RAM, Linux | Maya-L, 1M context, MTP drafting | 24.2 tokens/s | 376 tokens/s (212 at 2K) | v1.1.71 | @CDC6600 (#1110) |
| **RTX 4090 24 GB** (PCIe 4.0 x16), Ryzen 5 5600X, 128 GB RAM, Linux | Maya-L, 32K context | 23 tokens/s | 420 tokens/s | v1.1.71 | @lodos2005 (#1101) |

</details>

<details><summary><b>Inkling 2 Mini speed benchmarks</b></summary>

| Machine | Model | Decode (writing the answer) | Prefill (reading your prompt) | Release | By |
| --- | --- | ---: | ---: | --- | --- |
| **RX 7900 XTX 24 GB** (gfx1100), Ryzen 7 7800X3D, 32 GB RAM | unsloth UD-Q4_K_XL, 128K context | 109.1 tokens/s | 2267 tokens/s | v1.1.74 | @lazm0 (#1116) |

</details>

A token is about ¾ of a word. The speed holds as a conversation grows, and the first answers after a start are
the slowest while the caches fill with what you use.
