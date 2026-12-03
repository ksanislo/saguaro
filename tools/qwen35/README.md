# Qwen3.6-35B-A3B comparison tools (run by the manager)

The Qwen3.6-35B-A3B / Ornith-1.5-35B engine path (`engines/qfn/src/qwen35`, arch
`qwen35moe`) is checked against llama.cpp on a card, the way the Qwen3.8-Flash-Next
gate is. These are upstream's MIT comparison tools, restored from history (Strata
`tools/qwen35`, kept through the QFN intake): a text/KL check, a picture check, and the
llama.cpp side of both dumps. They are not part of the Saguaro build and the setup never
runs them - a person with a card and a llama.cpp checkout does, and reads the result.

* `q36_lgcmp.py A.bin B.bin` - two `--dump-full-logits` files (f32 `[steps][248320]`)
  compared: max `|dlogit|`, mean / max KL, top-1 agreement. The engine's `--serve` /
  `--tokens ... --dump-full-logits F` produces these; the text and KL of a new build
  should sit inside the 0.1.49 engine's own noise (`docs/QWEN36.md`).
* `q36_vision_cmp.py ...` - the picture gate (roadmap P5's card test): the engine against
  llama.cpp (mtmd) on the same GGUF + mmproj, same pictures. It drives the encoder with
  `q36_venc.py` (the `ENC` protocol of `vision-qfn`, the CPU reader), takes llama.cpp's
  side from `q36_mtmd_dump` (built from `q36_mtmd_dump.cpp`, below), and answers per the
  questions in the script; `pictures/` holds the fixtures (the 640x400 `shapes.png`, the
  text `code4217.png` and the 1024x1024 `big1024.png`, ~1,024 image tokens - the rows
  `docs/QWEN36.md` measured; `make_big_picture.py` regenerates the big one). The KL floor
  and the expected answers are in that page's "Pictures checked against llama.cpp".
* `q36_mtmd_dump.cpp` - llama.cpp's side of the picture check: the same GGUF and mmproj
  through llama.cpp's own mtmd library and graph (the M-RoPE positions of
  `mtmd_helper_eval_chunk_single`), the prompt's chunks, the greedy ids and every step's
  full logits. Built against a llama.cpp checkout with `libmtmd` (see the header comment
  for the compile line).
* `q36_venc.py EXE MMPROJ MODEL IMG ...` - drives `vision-qfn` over its `ENC` protocol and
  prints each picture's `SVE1` header and stats (the encoder file `q36_vision_cmp` lays
  over the engine's prompt).
* `q36_llama_dump.cpp` - llama.cpp's side of the *text* parity dump (the same GGUF, the same
  token ids, llama.cpp's own graph: layer outputs and full logits in the reference
  format). Built against a llama.cpp checkout, not the Saguaro tree:

  ```
  g++ -O2 -std=c++17 q36_llama_dump.cpp -I<llama>/include -I<llama>/ggml/include \
      -L<llama>/build/bin -lllama -lggml -lggml-base -Wl,-rpath,<llama>/build/bin -o q36_llama_dump
  ```

The engine binary these drive is `saguaro-qfn` (`engines/qfn`), which routes a
`qwen35moe` file to the `q36` engine path; run `saguaro-qfn --families` to see the
families the build was compiled with. Card tests live in `tools/card_tests/`.
