# REPORT-caught-up-tests2-144 - tests that cannot fail, part two (1.4.4)

Method (per PLAN-caught-up-tests2-144.md): for every cardless test in models/{qfn,glimmer,nemochonk}/tests
and the ten biggest serve/test_*.py (test_model_host.py set aside - part one's) I named the one line of
product code it guards, planted a fault on that line in a scratch copy of the tree (scratch/fault, a full
rsync + its own CMake build in scratch/fbuild), rebuilt only the affected test target, and ran the test.
A test that still passed with the fault in was to be repaired (one commit a file); none did - all 95
modules caught their planted fault, so nothing was repaired and no product or test file changed. Every
planted fault was reverted; the fault tree diffs clean against the worktree (models, src, include,
runtime, serve, engines) and `git status` is clean apart from this report. The serve ten, the qfn five
and eleven glimmer modules (place, kv_fmt, ring, read_host, read_split, stage_gate, rows, fake_host,
linear, mmvq_route, graphs) were re-run in the closing session with fresh faults - the first session's
exact fault lines for them were not recoverable from its logs; the other 69 rows stand as planted and
recorded there. Where a module guards two things it got two faults: test_dashboard below carries both of
its lines, and the first session's cycles gave the second fault to the pairs its records name.

## The list: test | guarded line | fault planted | caught before | now

| test | guarded line (product) | fault planted | caught before | now |
|---|---|---|---|---|
| serve/test_server.py | serve/server.py:7301 - the budget rule: an explicit max_tokens over the room is a 400 (`elif max_new > room:` -> ContextOverflow "exceeds the context") | the rejection disabled (`elif False:`) | yes - 2/253 FAIL (the over-context tests of both APIs) | unchanged |
| serve/test_dashboard.py | serve/admin.py:43 - set_context's range check (`lim["min"] <= n <= lim["max"]`); :87 - the run-config save on a good reload (`_save_context(svc, n)`) | range check disabled -> 3/109 FAIL; the save disabled -> 2/109 FAIL | yes | unchanged |
| serve/test_priority.py | serve/server.py:676 - FairLock._first's grant order (`q > p or (q == p and ahead)`: highest first, FIFO inside one priority) | the rule disabled (`if False:` - pure FIFO) | yes - 35/102 FAIL + 1 error | unchanged |
| serve/test_loop_guard.py | serve/loop_guard.py:177 - the trip threshold (`if r >= need[p]:`) | made unreachable (`+ 1000000`) | yes - 20/92 FAIL + 8 errors | unchanged |
| serve/test_models.py | serve/models.py:665 - _apply's `out = copy.deepcopy(cfg)` (the config's other keys kept) | `out = {}` (the other keys dropped) | yes - 11/72 FAIL + 31 errors | unchanged |
| serve/test_savings.py | serve/savings.py:471 - deepseek_peak's window (`6 <= g.tm_hour < 10`) | the end made inclusive (`<= 10`) | yes - 1/54 FAIL (the 10:00 boundary) | unchanged |
| serve/test_new_engines_ui.py | serve/model_pull.py:205 - the recommended rule (`small and len(cards) <= 2`) | the bound made `< 1` | yes - 3/48 FAIL | unchanged |
| serve/test_host_copies.py | serve/host_copies.py:655 - the stickiness (`owner[0] - first[0] < MARGIN_S`: the copy keeps the chat unless another saves a margin) | the margin made /100 | yes - 1/61 FAIL ("a small gain moves nothing"; run with MODEL_HOST_TEST_TOY=../build/saguaro-model-toy) | unchanged |
| serve/test_read_rate_true.py | serve/server.py:4369 - RateSampler.sample's stalled-second zeroing (`self.rate = 0.0`) | the zeroing removed (the rate stands) | yes - 1/18 FAIL | unchanged |
| serve/test_read_rate.py | serve/server.py:6047 - _wall_tick's `self.read_wall_s += now - self.read_wall_since` (the totals' wall-time denominator, overlap counted once) | the accumulation disabled (`+= 0.0`) | yes - 1/31 FAIL | unchanged |
| qfn_spec_test | models/qfn/qfn_spec.hpp:55 `kTrainedContext` | 262144 -> 131072 | yes - rc=1 ("the trained context is 262144") | unchanged |
| qfn_engine_test | models/qfn/qfn_model.cpp:190 - the decode-before-bind refusal (`if (!p_->engine) return Status::fail("qfn: decode: not bound")`) | the refusal disabled | yes - rc=139 (the unbound decode runs on) | unchanged |
| qfn_store_test | runtime/conv/src/store.cpp:175 spec_identity - the part shape (`std::to_string(p.bytes_per_cell)`) | zeroed | yes - rc=1 ("the identity carries every part's name and shape") | unchanged |
| qfn_lookup_test | models/qfn/qfn_lookup.hpp TextDrafts::pick - `int w = std::min(sure, room)` | sure -> sure+1 | yes - rc=1 ("only the sure ones"; "the MTP's first draft disagrees: its drafts stay") | unchanged |
| qfn_faults_test | models/qfn/qfn_faults.hpp:16 refused_for_memory - the batch-launch exclusion (`err.find("batch launch: ") == npos`) | the exclusion removed | yes - rc=1 ("a window that may run in part is no refusal") | unchanged |
| glm_grow_fail_test | models/glimmer/glm_devbuf.hpp DevBufT::ensure | free before alloc (the pre-fix order) | yes - rc=134 | unchanged |
| glimmer_head_test | include/saguaro/kernels/glimmer_linear_body.inc head_epilogue - the softcap | `t * softcap` -> `t` (the cap multiply dropped) | yes - rc=1 | unchanged |
| glm_tp_split_test | models/glimmer/kernels/glm_tp.hpp glm_tp_plan - `p.kv_head = rank / p.cards_per_kv` | -> `rank % p.cards_per_kv` | yes - rc=1 | unchanged |
| glm_tp_comm_test | models/glimmer/kernels/glm_tp_sum.inc - the F16 clamp | the NaN arm dropped | yes - rc=1 | unchanged |
| glm_tp_layer_test | models/glimmer/kernels/glm_tp.hpp glm_tp_split_cols_f32 | col0 ignored | yes - rc=1 | unchanged |
| glimmer_dflash2_test | models/glimmer/kernels/dflash2_cpu.cpp dflash2_gate_ok | the head_dim check disabled | yes - rc=1 | unchanged |
| glm_prefill_decode_test | src/kernels/cpu/glimmer_prefill.cpp - the causal edge | `k <= p` -> `k < p` | yes - rc=1 | unchanged |
| glimmer_act_int8_test | include/saguaro/kernels/glimmer_linear_body.inc rint_even_i | `std::nearbyint` -> `std::round` | yes - rc=1 | unchanged |
| glm_vision_test | models/glimmer/vision/glm_vision.hpp Limits::video_fps | 2.0 -> 4.0 | yes - rc=1 | unchanged |
| glm_tower_test | models/glimmer/vision/glm_tower.cpp - the READY width check | disabled | yes - rc=1 | unchanged |
| glm_decode_split_test | src/kernels/cpu/glimmer_attn.cpp - the merge loop | `r < gqa` -> `r < 16` (the S1 bug) | yes - rc=139 | unchanged |
| glm_rope_bits_test | models/glimmer/kernels/glm_attn_cpu.cpp glm_rope_step | the cos/sin tables swapped in the glm_rope_table call | yes - rc=1 | unchanged |
| glimmer_ref_test | models/glimmer/ref/fixture.hpp diff() - the error term | `got - want` -> `got + want` | yes - rc=1 | unchanged |
| glimmer_loader_test | models/glimmer/loader/gguf_loader.hpp unsupported_type_line | the mapped-type early return disabled | yes - rc=134 | unchanged |
| glm_attn_ref_test | src/kernels/cpu/glimmer_attn.cpp glimmer_out_gate | the sigmoid exponent sign flipped | yes - rc=1 | unchanged |
| glimmer_linear_fixture_test | include/saguaro/kernels/glimmer_linear_body.inc dequant_f32 | the element stride `i*4` -> `i*2` | yes - rc=1 | unchanged |
| glimmer_head_fixture_test | models/glimmer/kernels/head_cpu.cpp | vocab_off dropped from the window cell index | yes - rc=1 | unchanged |
| glimmer_dflash2_fixture_test | models/glimmer/kernels/dflash2_cpu.cpp | the final rms_norm reads enc_norm instead of out_norm | yes - rc=1 | unchanged |
| glimmer_spec_test | models/glimmer/glm_spec.hpp local_fixed_bytes | the `* 2` (K+V sides) dropped | yes - rc=1 | unchanged |
| glimmer_model_test | models/glimmer/glm_model.cpp attention() | the Q projection gemv reads W.w_gate instead of W.w_q | yes - rc=1 | unchanged |
| glimmer_layout_test | models/glimmer/glm_spec.hpp member_global_bpc | the `* 2` dropped | yes - rc=139 | unchanged |
| glimmer_kv_tier_test | models/glimmer/glm_kv_tier.hpp spill() | the destination `hb + v.split * rb` -> `hb` | yes - rc=1 | unchanged |
| glm_prefill_ref_test | src/kernels/cpu/glimmer_prefill.cpp | the query position `p = base + t` -> `p = t` | yes - rc=1 | unchanged |
| glimmer_cpu_slice_test | models/glimmer/kernels/cpu_slice.cpp ffn_share_q | the actq multiple-of-32 refusal disabled | yes - rc=1 | unchanged |
| glimmer_act_int8_fixture_test | include/saguaro/kernels/glimmer_linear_body.inc act_i8_scale | `amax / 127.0f` -> `amax / 128.0f` | yes - rc=1 | unchanged |
| glm_draft_loop_test | runtime/sched/src/host_loop.cpp | `stats_.drafts_offered += n` -> `+= a` | yes - rc=1 (its baseline rc=0 appended to the log - the seat was missed in the first curation) | unchanged |
| glimmer_place_test | models/glimmer/glm_place.hpp:122 aligned_cuts - the remainder distribution (`at += units / parts + (i < units % parts ? 1 : 0)`) | the remainder dropped | yes - rc=1 (the cuts 20/40/59 x 256, the TP2 edge count) | unchanged |
| glm_kv_fmt_test | models/glimmer/kernels/glm_kv_fmt.hpp:43 glm_int4_record_bytes | `head_dim / 8` -> `head_dim / 16` | yes - rc=134 (the plan's 4,160 B/token figure) | unchanged |
| glm_ring_test | models/glimmer/kernels/glm_store.hpp:32 glm_ring_capacity | `window + 16` -> `window + 8` | yes - rc=1 (the plan's 2,064 capacity) | unchanged |
| glm_read_host_test | models/glimmer/kernels/glm_read.hpp glm_ring_copy_segments - `if (m <= first_count) return 1;` | the boundary made strict (`<`) | yes - rc=1 (the wrap segment counts) | unchanged |
| glm_read_split_test | models/glimmer/kernels/glm_read_split.hpp:25 glm_split_slot | `(o ^ (key & 7))` -> `(o ^ (key & 3))` | yes - rc=1 (the slot formula the test recomputes) | unchanged |
| glm_stage_gate_test | models/glimmer/glm_stage_gate.hpp stand_back - the same-stage rule (`i.stage == (int) stage`) | removed (`i.stage >= 0`) | yes - the run hangs (rc=124 at the timeout; clean rc=0) | unchanged |
| glm_rows_test | models/glimmer/kernels/glm_store.hpp:104 glm_ring_view - `count = std::min(st.window, pos + 1)` | `pos + 1` -> `pos` | yes - rc=134 (the per-row view lengths) | unchanged |
| glm_fake_host_test | models/glimmer/kernels/glm_store.hpp:78 glm_ring_slot | `pos % capacity` -> `(pos + 1) % capacity` | yes - rc=1 (the ring records' placement) | unchanged |
| glimmer_linear_test | include/saguaro/kernels/glimmer_linear.hpp:149 min_n_in | `case 42: return 64;` -> `return 32;` | yes - rc=1 (the type-42 boundary) | unchanged |
| glm_mmvq_route_test | include/saguaro/kernels/glm_mmvq.hpp:86 mmvq_type_covered | `case 0:` (F32) added to the covered list | yes - rc=1 ("F32 must fall back") | unchanged |
| glm_graphs_test | models/glimmer/glm_graphs.hpp graph_switch_value | the unset `return 1` -> `return 0` | yes - rc=1 ("unset takes the route") | unchanged |
| nemochonk_vision_test | models/nemochonk/vision/vit_shared.hpp rope2d_freqs | the exponent denominator hd -> half | yes - rc=1 | unchanged |
| nemochonk_gdp_test | models/nemochonk/kernels/gdp_body.inc gdp_step_col - the delta rule | `(v - sk)` -> `(sk - v)` | yes - rc=1 | unchanged |
| nemochonk_gdp_fused_test | models/nemochonk/kernels/gdp_body.inc gdp_step_col_s | the same sign flip in the fused variant | yes - rc=1 | unchanged |
| nemochonk_dense_test | models/nemochonk/kernels/mm_body.inc mm_relu2_clamp_f | the `* limit` rescale dropped | yes - rc=1 | unchanged |
| nemochonk_mm_kquant_test | models/nemochonk/kernels/mm_body.inc nc_kq_scale_min | d/m swapped for j >= 4 | yes - rc=1 | unchanged |
| nemochonk_gdp_chunk_test | models/nemochonk/kernels/gdp_chunk_body.inc gdp_chunk_cumsum | made exclusive | yes - rc=1 | unchanged |
| nemochonk_gdp_chunk_gate_test | models/nemochonk/kernels/gdp_chunk.hpp gdp_chunk_path_of_cuda | `cc < 70` -> `cc <= 70` | yes - rc=1 | unchanged |
| nemochonk_mm_il_table_test | models/nemochonk/kernels/mm_il_table.hpp n_out_class | the boundary 4096 -> 4097 | yes - rc=1 | unchanged |
| nemochonk_mm_route_test | models/nemochonk/kernels/mm_route.hpp accepted() | Q6_K (14) dropped | yes - rc=1 | unchanged |
| nemochonk_nc_dev_settle_test | models/nemochonk/model/nc_dev.hpp speed_path_runnable | the STEP/READ_TC arch floor 75 -> 61 | yes - rc=1 | unchanged |
| nemochonk_nc_tp_comm_test | models/nemochonk/model/nc_tp_comm.hpp - the dtype refusal | disabled | yes - rc=1 | unchanged |
| nemochonk_nc_ep_test | models/nemochonk/model/nc_ep.hpp - the greedy pick | the stable_sort comparison `>` -> `<` | yes - rc=1 | unchanged |
| nemochonk_dense_k_types_test | models/nemochonk/model/nc_ops_cpu.cpp mat_supported | `|| moe::type_supported(type)` dropped | yes - rc=1 | unchanged |
| nemochonk_ref_test | models/nemochonk/ref/fixture.hpp diff() | `got - want` -> `got + want` | yes - rc=1 | unchanged |
| nemochonk_loader_test | models/nemochonk/loader/gguf_loader.hpp block_geometry_ext | IQ1_S bytes 50 -> 52 | yes - rc=1 | unchanged |
| nemochonk_gdp_fixture_test | models/nemochonk/kernels/gdp_body.inc gdp_conv_elem | the new input reads tap 0 instead of the last | yes - rc=1 | unchanged |
| nemochonk_dense_fixture_test | models/nemochonk/kernels/hc_cpu.cpp hc_read_norm | the mean divides by S instead of E | yes - rc=1 | unchanged |
| nemochonk_gdp_chunk_fixture_test | models/nemochonk/kernels/gdp_chunk_body.inc col_scan solve | the correction `dv -=` -> `dv +=` | yes - rc=1 | unchanged |
| nemochonk_dsa_test | models/nemochonk/kernels/dsa.hpp quant_key | the id `127.0f/amax` -> `amax/127.0f` | yes - rc=1 | unchanged |
| nemochonk_mqa_test | models/nemochonk/kernels/mqa.hpp mqa_scale | `1.0f / std::sqrt(dim)` -> `1.0f / dim` | yes - rc=1 | unchanged |
| nemochonk_moe_parity_test | models/nemochonk/moe/moe.hpp sigmoid_f32 | the exponent sign flipped | yes - rc=1 | unchanged |
| nemochonk_moe_fake_test | models/nemochonk/moe/moe_buffers.cpp moe_plan | w_up drops `* ne` | yes - rc=1 | unchanged |
| nemochonk_moe_ggml_test | models/nemochonk/moe/moe.hpp q8_K_quant | the iscale sign flipped (here the codes are compared directly) | yes - rc=1 | unchanged |
| nemochonk_mtp_parity_test | models/nemochonk/mtp/mtp.hpp mtp_rms_norm | `* w[i]` dropped | yes - rc=1 | unchanged |
| nemochonk_mtp_chain_test | models/nemochonk/mtp/mtp.cpp State::rollback | off by one (`n - rows + 1`) | yes - rc=1 | unchanged |
| nemochonk_moe_cpu_lane_test | models/nemochonk/moe/moe_cpu_lane.cpp finish_mx | the E8M0 scale read from `+1` | yes - rc=1 (NEMOCHONK_LANE_VECTOR=1) | unchanged |
| nemochonk_lane_pool_test | models/nemochonk/moe/moe_lane_pool.hpp dispatch | `std::rethrow_exception(terr_)` disabled | yes - rc=1 | unchanged |
| nemochonk_lane_split_test | models/nemochonk/moe/moe_lane_split.hpp split_dispatch record() | the body disabled | yes - rc=1 | unchanged |
| nemochonk_model_test | models/nemochonk/model/nc_model.cpp | the DSA Q-norm weight and bias swapped | yes - rc=1 | unchanged |
| nemochonk_gdp_replay_test | models/nemochonk/model/nc_model.cpp - the window staging | the conv copied onto the state slot (`wn + ge` -> `wn`) | yes - rc=1 | unchanged |
| nemochonk_flash_geometry_test | models/nemochonk/loader/layer_shapes.hpp gdp_shapes | d and v swapped | yes - rc=1 | unchanged |
| nemochonk_lanes_test | models/nemochonk/model/nc_lanes.hpp lane_finish | `s.drop()` removed | yes - rc=1 | unchanged |
| nemochonk_place_test | models/nemochonk/model/nc_place.hpp head_on | the unsplit head placed on the first card | yes - rc=1 | unchanged |
| nemochonk_model_place_fake_test | models/nemochonk/model/nc_model.cpp - the stage hand-off | the byte count `* 4` -> `* 2` | yes - rc=1 | unchanged |
| nemochonk_gdp_replay_tp_test | models/nemochonk/model/nc_model.cpp:1180 | `gs.h /= L.tp;` removed (the fault the test names) | yes - rc=1 | unchanged |
| nemochonk_tp_kq_test | models/nemochonk/model/nc_model.cpp cut_cols | `src_row` priced at `row_bytes(t.type, qk)` instead of `row_bytes(t.type, in)` | yes - rc=1 | unchanged |
| nemochonk_graph_fake_test | models/nemochonk/model/nc_graph.hpp StepKey::operator== | `ep` dropped | yes - rc=1 | unchanged |
| nemochonk_vision_seat_test | models/nemochonk/model/nc_vision.cpp NcTower::peak_bytes | room_for priced at max_side/2 | yes - rc=1 | unchanged |
| nemochonk_model_mtp_split_test | models/nemochonk/model/nc_model.cpp:261 | `loaded_->geo = loader::with_mtp_block(...)` removed | yes - rc=1 | unchanged |
| nemochonk_model_state_fake_test | models/nemochonk/model/nc_state.hpp StateLayout::kv_row() | `2 * kv_blocks()` -> `kv_blocks()` | yes - rc=1 | unchanged |
| nemochonk_dsa_device_test | models/nemochonk/kernels/dsa.cu - both score kernels | `lim = n0 + t + 1` -> `n0 + t` | yes - rc=1 (the cardless stub build) | unchanged |
| nemochonk_mqa_device_test | models/nemochonk/kernels/mqa.cu mqa_merge_kernel | `(float)(acc / l)` -> `(float) acc` | yes - rc=1 (the cardless stub build) | unchanged |
| nemochonk_mm_device_test | models/nemochonk/kernels/mm.cu mm_kquant_gemv_kernel | the staging writes every scale to `ds` instead of `ds + b` | yes - rc=1 (the cardless stub build) | unchanged |

All 95 caught their planted fault: none of the ninety-five could not fail as it stood, and nothing was
repaired. Nine first fault choices were invisible or invalid and were replaced by a fault on the line the
test actually guards - each a fault that did not break the guarded behaviour or sat on a path the test
never runs, not a test weakness: glm_prefill_decode_test's window-lo off-by-one (that test covers only the
global causal-only case); glimmer_model_test's read_attention qk-norm vectors (a printf probe showed
read_attention never runs in that test); glimmer_linear_fixture_test's dot_f32_act stride (gemv goes
through dequant_row); glm_rope_bits_test's table swap inside the helper (the test calls the shared helpers
itself, so only the call-site swap shows); nemochonk_mm_kquant_test's iscale sign flip (code*d is
sign-invariant and only the matmul output is compared); nemochonk_nc_dev_settle_test's arch floor 75 -> 70
(61 < 70 still rejects); nemochonk_nc_tp_comm_test's member-order reversal (TP2 with exact-integer
partials); nemochonk_gdp_chunk_gate_test's `cc < 75` (it broke the test's own static_assert at
gdp_chunk_gate_test.cpp:52 - a compile break, not runtime detection); glm_draft_loop_test's acc_pos faults
(the tiny drafter accepts 0 drafts).

## Files changed

None. No test passed with a fault in, so nothing was repaired and no product or test file changed - this
report is the only file written.

## Tests run and results

Every module ran one at a time: the 82 C++ baselines first (scratch/baseline-cpp-real.log, all rc=0;
glm_draft_loop_test's rc=0 line was appended when its seat was found missing from the first curation), then
each with its planted fault (the rc and the failing checks above). The runs:

- The C++ modules: the affected target rebuilt alone in the fault tree's build (ninja -C scratch/fbuild
  <target>), then run from its build directory; qfn_lookup_test and qfn_faults_test built standalone with
  g++ -std=c++20 (engines/qfn joins the CMake build only with CUDA/HIP on) - their clean builds ran rc=0
  first, the faulted ones rc=1.
- The serve ten: `python -m unittest serve.test_<name>` from scratch/fault with
  /opt/llm/saguaro/.venv/bin/python (this machine's system python3 has no jinja2, the venv does).
  test_host_copies ran with MODEL_HOST_TEST_TOY=../build/saguaro-model-toy; nemochonk_moe_cpu_lane_test
  with NEMOCHONK_LANE_VECTOR=1.

## HIP / CUDA

No product file changed (none was repaired), so no HIP syntax check and no CUDA build is needed.

## GPU tests left to the manager (none run here)

- Glimmer, labelled glimmer-device / metal / bench: glm_read_device_test, glm_read_beside_test,
  glm_lanes_device_test, glm_mmvq_device_test, glm_fast_routes_device_test, glm_attn_metal_test,
  glm_dflash2_metal_test, glm_head_metal_test, glm_read_metal_test, glm_read_bench, glm_rows_bench,
  glm_read_split_bench, glm_decode_bench.
- Nemochonk: nemochonk_ep_merge_device_test (tests/ep_merge_device_test.cpp),
  nemochonk_mm_gemv_parity_device_test (tests/mm_gemv_parity_device_test.cpp),
  dsa_topk_launch_test.cu, nemochonk_mm_native_route_device_test
  (tests/mm_native_route_device_test.cpp, label nemochonk-device), nemochonk_moe_read_device_test
  (tests/moe_read_device_test.cpp - the experts' card paths against the CPU rows; registered only when
  nemochonk_moe_read is a target), nemochonk_model_seams (tests/model_seams.cpp - G1's bisection, run by
  hand on a card), nemochonk_speed_ab (tests/speed_ab_main.cpp - the family's speed A/B, run by hand on a
  card). (nemochonk's dsa_device_test, mqa_device_test and mm_device_test DID run here -
  as cardless stub builds in scratch/fbuild/models/nemochonk/tests/device/ - and are in the list above.)

## Open questions

- glm_stage_gate_test's fault was caught by a hang, not an assertion: with the same-stage rule removed a
  read waits for a step that never comes in its stage and the test never ends (rc=124 at the timeout; the
  clean run is rc=0 in under a second). The catch is sound, but a deadline assertion in the test would turn
  the hang into a named failure - a test change, so left for the manager.
- The ten serve modules are the ten biggest serve/test_*.py by size; test_model_host.py (the fourth
  biggest) is part one's and was not re-run here.