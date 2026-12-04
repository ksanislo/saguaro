Qwen4 runs on Saguaro: Qwen4-35B-A3B from day one, on one GPU plus RAM - pick it in the setup, with a quant for 8, 12, 16, 24 and 32 GB cards and an 8-bit one.

1.2.8 with Qwen4 added; the rest of our work follows in the next releases.

**New model: Qwen4-35B-A3B**
- **In the setup:** `./saguaro.sh --setup` offers Qwen4-35B-A3B with a quant per card size (unsloth's UD quants and
  ggml-org's Q8_0); `--qwen4-quant` picks one without the menu. The n-gram ("engram") table stays in RAM and is read
  as needed, so it never takes VRAM.
- **Measured:** SPEEDS_PLACEHOLDER
- **Checked against llama.cpp:** XCHECK_PLACEHOLDER
- **Not in yet** (each in its own release when ready): drafting with the MTP layer, pictures, the BF16 weights, saved conversations on this model.

Based on Project Maya v1.1.90 (as 1.2.8).
