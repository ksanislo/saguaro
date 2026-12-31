# FIX-REPORT - REVIEW-RESULT-request-list-145 answered

Verdict: every FIX-FIRST finding fixed, every nit addressed; nothing deferred, no BLOCKED.md.
Branch saguaro/q1-request-list-145, base serve-capacity-145 (59d57e3). Fix commits: a9f97bcee6 (F1),
9899f509d8 (F2). The report REPORT-request-list-145.md carries the nit edits on disk (untracked, per
RULES.md:14) and stands at 49 lines, under its 50 cap.

## F1 - the row's `images` figure is dropped on every non-streaming request (FIX-FIRST) - FIXED, a9f97bcee6

What the review found: prepare() counts the request's pictures into the thread-local `self._req_images.n`
on the handler thread (serve/server.py), but on the non-streaming paths run()'s prologue - which reads the
count into `stat.images` - executes on the FRESH side thread `_collect_wait` spawns, where the thread-local
is empty, so `stat.images` is None and the ended row omits `images` on exactly the requests that carried
pictures. The code already carries the OTHER prepare()-set thread-local (`svc.embeddings.path`) across this
same hop; this one was not carried.

What changed (serve/server.py):
- `_collect_wait` now captures the count on the handler thread beside the embeddings file
  (`imgs = getattr(svc._req_images, "n", None)`) and sets it inside `work()` (`svc._req_images.n = imgs`),
  the same hop the embeddings file takes - so run()'s prologue reads it on whichever thread the answer runs
  on, and the ended row shows the pictures the request carried. One carry covers every call site that
  spawns the side thread: /v1/chat/completions, /v1/messages, ollama /api/chat + /api/generate, and the MCP
  multi-round loop (its rounds are iterated inside the same `make()` on that thread). The paths the review
  found unaffected are untouched: /v1/responses (prepare runs inside `_response_work`, on the iterating
  thread), the streaming paths and strata_resume (run()'s prologue runs on the handler thread).
- The two comments that assumed the same-thread read now say the carry: the `_req_images` definition site
  and the counting site in prepare().

Pinned (serve/test_requests.py, new `Pictures` class + `Reader` fake - a fake picture encoder: no card, no
picture decode, MockEngine underneath): four tests over HTTP - a non-streaming request that carried one
picture shows `images` 1, two show 2, a text-only one shows 0 (the count is known: 0, as the streaming row
has always shown it), and a streaming request that carried a picture shows 1 (that path read the count on
the handler thread already; pinned so the two cannot drift). Verified red without the carry: the three
non-streaming cases fail with the figure missing from the row while the streaming one passes - the review's
thread analysis exactly - and green with it. serve.test_requests: 25 OK (the review's 21 + the 4 new).

## F2 - REPORT-request-list-145.md is committed into the branch's tree (FIX-FIRST) - FIXED, 9899f509d8

`git rm --cached REPORT-request-list-145.md` (kept on disk, untracked - the file is in the shared git-dir's
exclude, so it stays out of `git status` noise), 7723ddd751's pattern, commit message naming RULES.md:14 and
tools/test_repo_tidy.py. tools.test_repo_tidy re-run after the commit: OK (it failed on this branch before,
as the review found).

## N1 - an MCP multi-round request yields one ended row per engine round - ANSWERED in the report

The report (on disk, untracked) now says which reading the branch takes: the contract's "one request that the
server continues by itself is ONE row" is read as its pause/slice examples - an MCP request the server
continues by itself shows one row per engine round, because every round is already its own turn record and
history row and the route reads the SAME records (the plan's rule). No code change: the review rules the
per-round rows defensible, and merging rounds into one row would be the second bookkeeping the plan bars.

## N2 - the fair-read post-resume yield wait falls inside `read_s` - ACCEPTED AS DOCUMENTED

The report's note (unchanged) documents it as the scheduler's hand-off, not a pause this request chose. The
review offers "accept as documented or book it"; booking it would move the /capacity paused count the review
finds exact, for a wait the request did not choose. No change.

## N3 - report wording: `stream` "left out if unknown" - FIXED in the report

The `stream` row now reads "always known: it streamed or it did not" (the code emits `bool(...)` - serve/
server.py's prologue sets it on every request). The `images` row was corrected the same way while there -
"prepare()'s count, 0 when it carried none" - which is what F1's fix makes true on every path.

## Gates (all CPU-only, one module at a time, after the fixes)

- serve.test_requests - 25 OK (the plan's schema test, re-run at the final tip).
- serve.test_route_auth - 16 OK.
- serve.test_capacity - 43 OK.
- tools.test_api_doc - 4 OK.
- tools.test_repo_tidy - OK (after F2; run before this report's own commit - see the note below).

## HIP / CUDA

No HIP part: the branch's whole diff (59d57e3..HEAD) touches no .cu/.cuh/.hip/.cpp/.hpp file - five files,
CHANGELOG.md, docs/USING.md, serve/server.py, serve/test_requests.py, serve/test_route_auth.py, all Python
or markdown - so there was nothing to compile and no HIP syntax check was run (per the brief: files with no
HIP part need no HIP check; the 668-file sweep stays with integration). No CUDA target touched - nothing
built, nothing owed.

## GPU tests left to the manager

None. The plan is "Python only, no cards" and every test here runs on MockEngine - the review reached the
same conclusion ("GPU / real-engine tests: this change has none to leave to the manager"). No GPU test
binary, no engine, no nvidia-smi load was run or built in this fix round.

## Process notes

Worktree-relative paths only (the sanctioned venv python outside, never a card); no temp files were needed
(scratch/ stands as it was); no cd out, no git stash, no pkill -f / pgrep -f; no sub-agents; test modules
one at a time; named-path `git add` per commit, never `git add -A`; no Co-Authored-By / Claude-Session /
Assisted-by lines; nothing pushed; serve/qfn_engine.py untouched; no new SAGUARO_* read (env_reads_allow.txt
untouched); D-069 clean (no card product name in any change).

This report's own commit: the brief says commit it; RULES.md:14 and tools.test_repo_tidy.py bar tracked
task files and the test's own failure text says "drop them at the merge" - the standing pattern across the
sibling task branches (02a2930d56, 672958e610, 5898bfa0b7, 043fa8e374, all after the 12-28 rule) is to
commit FIX-REPORT.md named-path -f past the shared git-dir exclude (info/exclude line 43), dropped at the
merge. Followed; tools.test_repo_tidy was run green before this commit, and this file is the one task file
it will flag until the merge drops it.