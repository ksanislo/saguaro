# REPORT-engine-json-depth-146
No: all four C++ JSON parsers the engines use recursed without a limit. CPU probes (own process, 8 MiB
stack): 1K nesting parses, 100K and 5M SIGSEGV - all four (scratch/step2-results-146.md, gitignored).
1. Inventory - strata_fmt::json_parse (src/strata_fmt/sf_json.h, throws; --settings-file, --facts,
   .strata manifest, qfn_engine/qfn_host/host_main); wire JsonParse (runtime/wire/wire_gen.cpp from
   tools/wire/gen.py, wire_error; every frame's JSON header incl. bgen sampling; kMaxFrame caps size
   not depth); dmtp Parser (engines/qfn --draft-model config.json + safetensors header); loop_adapter
   JsonParser (--loop-adapter safetensors header + .json, CUDA-only). Tool schemas are never parsed in
   C++ (Python renders them into prompt text); client HTTP bodies hit Python json.loads -> RecursionError
   -> serve/server.py already 400s (unchanged).
2. Probes as above; step 2 first moved the dmtp/loop_adapter parsers into headers verbatim
   (commit 1d0445256a) so CPU tests run the GPU build's code.
3. Fix: one constant maya::kMaxJsonDepth = 256 (include/saguaro/json_depth.hpp); each parser's own error
   past 256 (throw / wire_error / ok=false), containers only. Files: the constant, sf_json.h, gen.py +
   regenerated wire_gen.cpp (--check ok), dmtp_json.hpp, loop_adapter_json.hpp, CMakeLists.txt,
   engines/qfn/CMakeLists.txt, tools/test_wire_cpp_codec.py; one test each: tests/sf_json_depth_test.cpp,
   wire_gen_test.cpp depth block, dmtp_json_test.cpp, loop_adapter_json_test.cpp.
Tests (CPU, all pass): the four new depth tests (256 levels parse, 257 refused with the parser's own
error); settings_file_test; recorded_facts_test (54 checks); tools.test_wire_cpp_codec; probes re-run:
all four refuse cleanly at 1K/100K/5M. CUDA (nvcc 13.1, sm_75, -j6): strata_kernels strata_engine
strata_fmt qfn_model + the test targets, 0 errors. HIP -fsyntax-only clean: dmtp.cpp, loop_adapter.cu,
wire_gen.cpp, strata_pack.cpp (full sweep left to integration).
For the manager: GPU-run the bgen path with deep vs shallow sampling headers on a card; the two new qfn
tests are CPU-only binaries, run them anywhere. Open questions: none blocking - wire is not yet on the
production path (its refusal is the wire err frame); when it goes live, confirm wire_error maps to 400.
