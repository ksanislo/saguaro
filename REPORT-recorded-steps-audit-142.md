# REPORT-recorded-steps-audit-142
Status: complete. Reading-only audit, no code changed, no build, no card run, no tests run.
Deliverable: docs/research/RECORDED-STEPS.md (150 lines, committed 1f28b5290c).
Faults: F1 Glimmer failed growth frees step_logits before the ws_gen bump (proven in code);
F2 ds4 static sites shape-checked only, pointer values unchecked (inferred);
F3 ling capture failure leaves the stream capturing (inferred).
Safe as checked: ik2 (fixed VA + device-side tables), mm3, glm-5 core, qfn (epoch + HostGate);
hy4 has no recorded steps; models/glm is a wrapper over glm-5 core.
Open: confirm no ds4 static site takes a take-moved expert address; card-check Glimmer F1 fix
(alloc-before-free / bump before free) once scheduled.
