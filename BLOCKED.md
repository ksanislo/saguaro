# BLOCKED - fast-status-145 review

The plan's step-3 latency criterion fails on this shared review machine (3/3 runs, worst 264-288 ms vs the 200 ms
limit), and whether the plan's 400 ms "busy test machine" allowance covers this machine is a scope decision only
the manager can make.

Why: the committed test (serve/test_fast_status.py) applies the 400 ms allowance only when load exceeds the core
count (line 133-141); this box sits at load 17-26 on 40 cores (shared, 3 users, other tenants' work), so the 200 ms
limit applies and test_writing_16_chats_and_tokenize fails every run (worst 287.6 / 274.3 / 283.0 ms; p50 ~115-125 ms).
The coder cannot settle this alone: the residual tail is GIL/scheduler contention under the scenario's own continuous
1 MB tokenize plus shared-box load - the snapshot mechanism removed the lock/disk/child-process waits (idle-machine
worst 237.8 -> 115.5 ms per the report) but cannot remove that tail. Bringing the test green here means either
loosening its busy detection/limit - which the brief routes to the manager as a weakened assertion - or a change
beyond the plan's mechanism.

What I tried: ran the plan's test module three times on this machine (full suite once: 6/7 pass, the tokenize
scenario fails; the scenario twice more alone: fails both times, numbers in REVIEW-RESULT.md F1). Verified the
other six scenarios pass with wide margin and the fix's mechanism is sound (payload methods shared by route and
refresher, no nested locks, switch-off path intact). Did not run the coder's scratch measurement harness (the brief
limits me to the test modules the plan names) and did not check out the base for a before/after here (read-only).

What would unblock it: the manager decides one of -
1. this machine is a "busy test machine" within the plan's allowance: the coder then corrects the busy detection
   (or the manager waives the limit for this scenario on shared boxes); worst 264-288 ms is under 400 ms;
2. the 200 ms limit must hold under a continuous 1 MB tokenize on any machine: the plan's mechanism cannot deliver
   that (GIL contention is inherent to pure-Python tokenization) and the step-3 criterion needs re-scoping;
3. the scenario is re-run on a quieter machine and the manager accepts the coder's idle-machine numbers
   (worst 115.5 ms) as the criterion being met.

See REVIEW-RESULT.md for the full review (verdict FIX-FIRST on this ground, plus two minor code findings: F2 the
/metrics KeyError window, F3 the engine_stamp cache breaking strict byte-identical OFF behaviour).