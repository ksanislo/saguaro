# g12 - mortar card batch 18: the HIP BUILD FAILS (ROCm clang), so no card result

`cmake --build build-hip --target maya-hy4` on mortar (ROCm 7.1, gfx1201) on test branch = dev + g12:
```
stopped; listeners 1
      |             ^~~~~~~~~~~~~~~
/storage/llm/sag-cardtest/src/hy4/hy4_model.cu:4441:47: error: arithmetic on a pointer to void
 4441 |         if (hipMemMap((hipDeviceptr_t) r.base + off, (size_t) bytes, 0, h, 0) != hipSuccess) {
      |                       ~~~~~~~~~~~~~~~~~~~~~~~ ^
/storage/llm/sag-cardtest/src/hy4/hy4_model.cu:4442:13: warning: ignoring return value of function declared with 'nodiscard' attribute [-Wunused-result]
--
      |         ^~~~~~~~~~~~~ ~
/storage/llm/sag-cardtest/src/hy4/hy4_model.cu:4451:53: error: arithmetic on a pointer to void
 4451 |         if (hipMemSetAccess((hipDeviceptr_t) r.base + off, (size_t) bytes, &a, 1) != hipSuccess) {
      |                             ~~~~~~~~~~~~~~~~~~~~~~~ ^
/storage/llm/sag-cardtest/src/hy4/hy4_model.cu:4452:13: warning: ignoring return value of function declared with 'nodiscard' attribute [-Wunused-result]
--
      |             ^~~~~~~~~~~~~~~
/storage/llm/sag-cardtest/src/hy4/hy4_model.cu:4453:53: error: arithmetic on a pointer to void
 4453 |             if (hipMemUnmap((hipDeviceptr_t) r.base + off, (size_t) bytes) != hipSuccess) hipGetLastError();
      |                             ~~~~~~~~~~~~~~~~~~~~~~~ ^
/storage/llm/sag-cardtest/src/hy4/hy4_model.cu:4453:91: warning: ignoring return value of function declared with 'nodiscard' attribute [-Wunused-result]
--
      |                          ^~~~~~~~~~~~~~~
/storage/llm/sag-cardtest/src/hy4/hy4_model.cu:4462:53: error: arithmetic on a pointer to void
 4462 |             if (hipMemUnmap((hipDeviceptr_t) r.base + off, (size_t) bytes) != hipSuccess) hipGetLastError();
      |                             ~~~~~~~~~~~~~~~~~~~~~~~ ^
/storage/llm/sag-cardtest/src/hy4/hy4_model.cu:4462:91: warning: ignoring return value of function declared with 'nodiscard' attribute [-Wunused-result]
--
```

ROCm's clang rejects arithmetic on void* (a GNU extension nvcc accepts) - the HIP syntax check did not catch it. Cast to
uint8_t* / char* (as the rest of hy4_model.cu does) at :4441, :4451, :4453 (and any other new void* arithmetic in g12's diff:
grep it). Then make tools/hip_syntax_check (or whatever check you ran) fail on this: add -Werror=pointer-arith or the
flag ROCm clang uses so the next void* arithmetic is caught off the card. Rerun on mortar: the same two memory pairs.
