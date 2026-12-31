# REPORT-request-list-145 — GET /requests and the two naming headers

Branch saguaro/q1-request-list-145.  Steps 1-3 (ddb86d4, 0bc42e5, cae8807), the finish fix (22ada31), the contract
test (3c19fba).  Python only - no HIP part (no .cu/.cuh touched); GPU / real-engine tests left to the manager.

## Contract field -> source (ref/CHOLLA-API.md:41-47); a figure that is not at hand is left out, never guessed
| field | source (the records /metrics and the turn record already keep - no second bookkeeping) |
|---|---|
| id | X-Saguaro-Request-Id, <=64 [A-Za-z0-9._-], else ignored; left out if absent (also on the done: log line) |
| model | the server's model name |
| client | X-Saguaro-Client, <=32 [A-Za-z0-9._-], else ignored; left out if absent |
| rank | the request's rank, else RANK_DEFAULT (5) |
| state | ended; live: queued / paused / reading / writing from the FIFO set, at_engine and first_token |
| at | queued_at - when it entered the line |
| stream | the request's stream flag; left out if unknown |
| images | pictures this request carried; left out if none |
| prompt_tokens | the prompt's token count; left out if 0 |
| reused | the engine's own figure (last / heartbeat), clamped to prompt_tokens; left out if it reports none |
| reused_from | the engine's ctx_source (gpu->card, ram->ram, disk->file), only when it can only be this request's; left out if absent |
| read | tokens read: the counted path's, the engine's, or 0 when it never held the engine |
| output_tokens | tokens written |
| tok_s | ended: the whole answer over its write_s (pauses out); live: the last second's rate |
| wait_s | started - queued_at (the queue); never inside read_s / write_s |
| paused_s | the pauses' seconds (read + write); a live row counts the pause in flight too |
| first_token_s | queued_at -> first_token ("from at") |
| read_s | the engine's own read time, else the wall clock minus the pauses; the pauses never inside |
| write_s | first_token -> end minus the write pauses; the pauses never inside |
| others_running | MISSING - left out: nothing here measures the mean of the others running over this one's read/write time |
| drafts | offered / accepted from the engine's last figures, ended rows only; left out if it reports none |
| started | ended: started, or wrote, or read>0; live: state != queued |
| ended_at | when it ended (ended rows only) |
| finish | stop / length / tool_calls / cancelled / error from the finish, counted, tool-call and exception |
| error_code | the errors.Kind code when finish is error and one is known; left out otherwise |

Top level: rev is the clock as chats_rev (the ring's rev + 1, seeded from the time); complete is false when rows after
`<rev>` have left the ring or `<rev>` is from before this start.  rev / complete / after are not row fields.

## Notes
- others_running is the one field left out for want of a source.  A mean over time would be a second bookkeeping
  beside /capacity and the turn record, so none was added.
- reused, reused_from and drafts are left out on every MockEngine row (it reports no ctx_source, no last figures); a
  real engine that reports them fills them.  reused_from only when the engine's ctx line can only be this request's.
- The post-resume yield wait (the pause that ends as a sliced request goes on) is not booked to paused_s: it is the
  scheduler's hand-off, not a pause this request chose.  Documented here, not changed.
- finish fix (22ada31): a request cut before the engine took it kept finish="length" (its init) and so read as "error"
  with no code; both early returns now set finish="cancel".  Only the /requests row is affected.
- /capacity was missing from test_route_auth's ROUTES table (already red at HEAD); step 1 added it and /requests.
- Tests green: serve.test_requests (21), serve.test_capacity (43), serve.test_route_auth (16), tools/test_api_doc (4).
- The contract's last line, timed: 1000 GET /requests under 16 live chats, worst call 5-9 ms (limit 200); a stream
  timed alone vs polled is not held up.  The naming pin finds no marker in any row or in the finished answer.