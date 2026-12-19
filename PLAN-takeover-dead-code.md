# takeover-dead-code - remove what p3-delete-solo-session left inert (1.4 P3 follow-up)

Base: p3-delete-solo-session (saguaro/q1-p3-delete-solo-session, review passed). Read ref/REPORT-p3-delete-solo-session.md
"Follow-ups". Its only producer (the BADM block) is gone, so delete, in separate commits:
1. The SAGUARO_SLOT_TAKEOVER machinery in engines/qfn/src/program/generate.cpp: TakeoverJob, its queue + worker,
   slot_pregrow / slot_pregrow_start, takeover_land (its two BADM prints), takeover_save, takeover_queue_cap and the
   SAGUARO_SLOT_TAKEOVER* settings (remove from env_switches / docs; regenerate env_switches.py).
2. serve/qfn_engine.py's BADM branch and the control-line PP/RDONE read handling no engine speaks now (update the
   test fakes that still emit them).
3. SAGUARO_SLOT_ADMIT: drop it from families/qfn.py SPLIT_ENV; the engine still reports it as gone at load.
Behaviour identical for every live path. Verify: CPU ctest (top-level + engines/qfn), serve suite, the tools modules the
report lists (test_gen_region_map + gen_region_map --check, test_check_env_ban, test_cfg7_completeness, test_setup_qfn),
a CUDA sm_75 build of saguaro-qfn (-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc), the HIP syntax check.
REPORT-takeover-dead-code.md (lines removed per item). Named paths, plain messages, no attribution, no push.

MANAGER CALL (12-19, on the review's FIX-FIRST about serve/test_room_wait_bound.py): ACCEPT the restated pin. The review's
own evidence shows the old ">= 3 waiting at once" figure was an artifact of the old fake's shared-slot BADM; under the
per-slot fake the waits stagger, the strict variant fails for that reason only, and every behaviour the test exists to
pin (wait begins, elder forms, the late request is not starved, each refused once then answered, clean end) is still
asserted. No redesign required. N1 (the stale SAGUARO_SLOT_ADMIT row, docs/SETTINGS.md:2394): fix it in this branch
(one docs line). Then review passed.
