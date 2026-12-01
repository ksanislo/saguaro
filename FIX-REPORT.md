# FIX report - pr-take-3 against REVIEW-RESULT.md (review of b48fcafa2..1f1c29811)

CPU-only pass; no GPU device, no CUDA/HIP toolchain used (this fence has none). Four commits:
9a456c7e5 (finding 1), f2b7f59c6 (finding 2 + its test), 5df1605ef (nit 3), 63a8a7ce9 (nit 4).

## Finding 1 (FIX-FIRST, critical): reduce_rows mixed rows - FIXED (9a456c7e5)

`src/kernels/cuda/glm_dense_mv.cuh` `detail::reduce_rows<N>`: one shared butterfly folded DIFFERENT rows'
partials together at every step where `n > 1`, so after `o=16` all lanes held one mixed value and every
storing lane wrote that same wrong sum to all RT rows (RT=4 at n_in=2048, RT=2 at 4096/8192; RT=1, i.e.
n_in=16384 and the BF16 rows, were fine). Replaced with the review's correct form: **N separate butterflies**
- per row `i`, `v[i] += shfl_xor(v[i], o)` for `o = 16, 8, 4, 2, 1`, exactly `mv`'s `warp_sum` order - after
which every lane holds every row's sum and row `rr` is read back at lane `rr*(32/N)` (the store at the
call site, `rr = lane / (32 / RT)`, is unchanged; `tot` now selects `v[rr]` with `N`-way predication, no
dynamically indexed register array). A `static_assert` pins N to 1/2/4 (the shapes `Cfg` uses).

Verified on CPU: `scratch/fix/reduce_fix.c` replays the new function against the `warp_sum` order bit-for-bit
for N = 1/2/4 over 500 random-float warps each - each lane gets exactly row `lane/(32/N)`'s warp_sum result
(bits equal), distinct rows stay distinct, and the old fold on the same inputs reproduces the symptom (all
stored rows equal). N=1 (BF16 path) is bit-identical to the old code by construction, so its rows are
untouched behaviour. "bit-identical to mv's per-call arithmetic" (the review's dmv_sim result) + per-row
warp_sum order (verified here) is the full identity, arithmetically; on-card it still needs the manager's
KL/top-token A/B.

Why NOT default-off / restrict-to-16384 (the review's "minimum to merge"): that bar existed because the
kernel computed wrong rows; the root cause is fixed, and no shipped Saguaro card takes the path anyway
(the sm_80+ / 163,840 B gate keeps the whole fleet on `mv`'s kernels), so `SAGUARO_GLM_DENSE_MV` keeps the
opt-in-on-supporting-cards default the plan's docs row asked for. The owed sm_80+ A/B + KL check stays owed
and is still blocking for trusting the feature (see the manager list); it now also re-checks speed, since
the honest reduce does N butterflies where the buggy one did one fold.

Upstream #1413 carries the same bug verbatim (the header was byte-identical to it). Filing the report is
manager/human work (no network from this worktree); the draft: *glm_dense_mv.cuh `reduce_rows<N>` (and thus
every RT>1 shape: the 2048 rows at RT=4, 4096/8192 at RT=2) sums one shared butterfly across the row axis -
at o=16 lane L mixes v[i] with partner's v[i+n/2], different rows - so after the fold all lanes hold one
mixed value and all RT stored rows get it; only RT=1 shapes are right; reproduces under any sm_80+ card
comparing a 2048-input GEMV against mv_kernel_t<12>; the fix is N separate butterflies with the row stored
at lane rr*(32/N) - see this commit.*

## Finding 2 (MEDIUM): jstr arm leaked the held prefix and bypassed the check - FIXED (f2b7f59c6)

`serve/frontend.py`: while `sunknown` holds an undeclared field's `"name":` prefix, the `jstr` arm now
**buffers the value's pieces** (`self.sjval`) instead of `args(rest)`-streaming them, and on the value's
clean close emits `self._jval("")` = `_raw_prefix`'s markup check + the held prefix + the pieces, in order;
`_close_scan`'s `jstr and sval_started` arm likewise flushes via `_jval('"') + '"'` instead of closing bare
(a value that completes whole still takes the raw path, which always ran the check). A held field is now
silent until checked: no keyless pieces, no prefix loss, no rejection bypass, nothing left dangling in
`sunknown` at the close. `sjval` resets with the scan.

Test (`GlmToolProtocol.test_streaming_quoted_value_of_a_held_field`, serve.test_server): builds the parser
with both flags (the DSML-rewriter gate and `reject_tool_protocol`) plus the schema a future template pair
would pass, and pins: pieces AND key held while streaming; prefix + pieces in order after the check (final
args parse); markup in the value -> ValueError at the clean close with nothing sent; markup -> ValueError
from `finish()` when the call dies inside the string; a clean unclosed string still closes to parseable
JSON. One nuance beyond the review's note: with `dsml=True` the parser also drops `self.schemas`
(`frontend.py:1518`), so `scheck_unknown` cannot even become true from the constructor flags - the gap was
doubly unreachable, and the new path is what a future DSML+GLM template that wires schemas in would hit;
noted for the u88 merge. No shipped-template behaviour changes (serve.test_server 216 ok, 215 + this one;
test_inkling2_frontend 45 ok as before).

## Nit 3: test class below `__main__` - FIXED (5df1605ef)

`GlmToolProtocol` moved whole above the mid-file `if __name__ == "__main__":` in `serve/test_server.py`;
`python serve/test_server.py GlmToolProtocol` finds it now (2 ok). The classes the base already left below
that block (`AllowNetworks` and the rest) stay where they are - out of this review's scope.

## Nit 4: identity claims restated as fact - FIXED (63a8a7ce9)

`docs/SETTINGS.md` `SAGUARO_GLM_DENSE_MV` row: "every row's sum bit-identical to `mv`'s" -> "each row's sum
taken through `mv`'s butterfly order (CPU-verified identical here; upstream's shipped `reduce_rows` folded
different rows' partials together at every width but 16384 - fixed in this port, and the on-card
KL/top-token identity check is owed)". CHANGELOG 1.2.5 #1413 line: same reword, and its "(author: ... KL 0)"
keeps the author's numbers but says plainly that upstream's KL cannot have covered the widths its reduce
mixed, that this port fixes the mixing, and that the sm_80+ A/B + KL/top-token check stays owed "before the
claim is ours".

## Re-run here (CPU only, one module at a time)

- `serve.test_server`: **216 OK** (215 before + the new jstr test; CI way and, for the moved class, the
  direct `python serve/test_server.py GlmToolProtocol` too).
- `serve.test_inkling2_frontend`: **45 OK** (skipped=1), unchanged.
- `scratch/fix/reduce_fix.c` (gcc -O2): ALL OK - the new reduce_rows bit-exact vs warp_sum's order, N=1/2/4.
- `tools/saguaro/extract_qfn_engine.py`: re-derives `serve/qfn_engine.py` byte-identical (153 definitions;
  the serve/frontend.py change is not part of it) - tree stayed clean.
- `tools/check_hip_compat.py`: clean. `tools/saguaro/rename_upstream.py --check`: clean over the touched
  paths (nothing to rename; `DS4_EXL3_NT` untouched).
- `tests/ds4_pool_test.cpp`: not re-run - #1417's file is untouched by this pass, and the review ran it
  green at this same tree state.
- `src/kernels/cuda/glm_dense_mv.cuh` was not compiled (no nvcc/hipcc on this fence); the change is one
  self-contained `__device__ __forceinline__` function with no new includes or symbols.

## Left to the manager (GPU - unchanged from REVIEW-RESULT.md, one addition)

1. saguaro-ds4 build with #1417 (+ the #1417 lane profile).
2. glm_fast sm_75 build + HIP syntax check of the touched TUs (`glm_fast.cu`, `exl3.cu`) - now also covers
   the reduce_rows fix's compile on CUDA (the header is CUDA-only, but its TU is in both checks' scope).
3. 9070 XT (gfx1201) A/B of `DS4_EXL3_NT=1/2/3` before any config turns it on.
4. sm_80+ A/B + KL/top-token identity check for #1413 (blocking for trusting the feature; now also re-times
   it - the fixed reduce does RT butterflies where the buggy fold did one).
5. File the upstream #1413 `reduce_rows` bug report (draft in finding 1 above).
