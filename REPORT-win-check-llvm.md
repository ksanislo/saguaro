# win-check-llvm: START-SAGUARO.bat --check does not mention LLVM / clang-cl

**Date:** 2026-12-09  
**Base:** saguaro/release/1.3.5 (v1.3.5-rc5)  
**Branch:** saguaro/q1-win-check-llvm  
**Commit:** 93720cef6

## Problem

The tester reported that `START-SAGUARO.bat --check` flagged CUDA and Build Tools as missing but said nothing about LLVM/clang-cl. The LLVM requirement only came up after a model was picked in setup.

Since 1.3.5, the Windows build needs LLVM (clang-cl) for C++ compilation (win-setup-clangcl). The `check_pc` function already has the clang-cl check (saguaro.py:2518-2527), gated on `family in ("qfn", "qwen4")`. However, the `--check` flow's family resolution at saguaro.py:14728 was missing QWEN4 from its family dict, so `--check --model Qwen4` resolved to "glm" instead of "qwen4", and the clang-cl check never fired.

## Fix

Added QWEN4, LING, and MM3 to the `--check` flow's family dict at saguaro.py:14728:

```python
fam = "ernie" if ernie else "deepseek" if ds4 else {HY4: "hy4", IK2: "ik2", QFN: "qfn", QWEN4: "qwen4",
        LING: "ling", MM3: "minimax"}.get(a.model, "glm")
```

Now `--check --model Qwen4` resolves to "qwen4", which triggers the clang-cl check in `check_pc`, listing LLVM/clang-cl (found / missing + the install hint) the same way it lists CUDA and Build Tools.

LING and MM3 were added for completeness (they don't need clang-cl, but the dict should match `choose_family`'s dict).

## Files Changed

1. **saguaro.py** (line 14728): Added QWEN4, LING, MM3 to the `--check` flow's family dict
2. **tools/test_setup_clangcl.py**: Added `CheckFlowFamilyResolution` test class with 2 tests verifying the family dict includes QWEN4, LING, and MM3
3. **CHANGELOG.md**: Added one line documenting the fix

## Tests

Ran `python3 -m unittest tools.test_setup_clangcl -v`:
- **29 tests, all passed** (0.231s)
- New tests: `CheckFlowFamilyResolution.test_qwen4_is_in_the_family_dict`, `CheckFlowFamilyResolution.test_ling_and_mm3_are_in_the_family_dict`

## GPU Tests

None. The fix is CPU-only (family resolution logic). No GPU tests needed.

## Open Questions

None. The fix is straightforward and matches the plan's requirements.

## Notes

- The fix ensures that `--check` lists LLVM/clang-cl for any engine that needs it (qfn, qwen4), the same way it lists CUDA and Build Tools.
- The clang-cl check in `check_pc` was already implemented (added by commit 755456021 for win-setup-clangcl step 1). The only gap was that `--check`'s family resolution didn't include QWEN4.
- The test verifies the fix by checking the source code (using `inspect.getsource`). This is a simple test that verifies the family dict includes the expected entries.