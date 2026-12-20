# tools/gate

## --hold-unloaded URL,MODEL,KEYFILE (PLAN-bench-hold-unloaded)

A fronting llama-swap can reload the model mid-measurement - a client request two minutes into a Q6_K A/B
reloaded production Qwen4 on mangonel 12-20 and every run then failed on "1.75 GiB free" - so the gate's
measuring runs (the plan names the G3 and p3_exit paths) take the optional `--hold-unloaded URL,MODEL,KEYFILE`:
before the measurement the gate POSTs `URL/api/models/unload/MODEL`, and while it runs a watcher thread repeats
the unload whenever `URL/running` lists MODEL, logging each re-unload with its time; those runs are marked
`"disturbed"` in the result JSON (`hold_unloaded`: the spec's keyfile path, the flag, the events) so the verdict
can drop or flag them, and at the end nothing is reloaded - the caller does that. The API key is read from
KEYFILE and sent as the `x-api-key` header from the file - never on a command line, never in a URL, never in a
log line or the result JSON; a malformed spec or an unreadable keyfile refuses before any measurement. The
mechanism is `tools/gate/hold_unloaded.py` (pinned by `tools/gate/test_hold_unloaded.py` against a fake HTTP
server - no card, no real llama-swap), and `tools/p3_exit.py --hold-unloaded` rides it on its g3 check.