# G9 merge onto dev (manager) - FIX-FIRST: reconcile with P125l, now in dev
Dev (saguaro/qfn-first) gained P125l + G2 in src/ik2/ik2_main.cu since this branch started: a STOPped read keeps what it
read when the conversation is kept (keep_n > 0, and with a drafter only under SAGUARO_IK2_DRAFT_SNAP), at read_pos (an
int, 0 = nothing read, set at the two g_cancel checks), with READY saying " keepread" where that keep is real. This
branch adds PAUSE keeping (read_pos a size_t starting at L, a snapshot when g_pause and read_pos > L) and READY
"stop pause". `git merge saguaro/qfn-first` conflicts in 3 places: the READY line (~10932), read_pos's declaration
(~11713), the stopped-read keep (~11802).
FIX-FIRST 1: merge dev into this branch and reconcile into ONE keep mechanism: a STOP or a PAUSE that ends a read keeps
it at read_pos under the same conditions (keeping on, the drafter gate), one snapshot rule, one read_pos type/meaning
(say which and why), and READY announcing exactly what works: "stop", plus " pause" if PAUSE is wired, plus
" keepread" under P125l's conditions (multi path: what each keeps). Keep both branches' tests passing
(serve/test_priority.py, the ik2 tests); build saguaro-ik2 for CUDA sm_75 in a NEW dir under scratch/ + a HIP syntax
check. Do not start servers or touch GPUs. Commit; FIX-REPORT.md.
