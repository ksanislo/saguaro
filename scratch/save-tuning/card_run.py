#!/usr/bin/env python3
"""scratch/save-tuning/card_run.py - the manager's card driver for save-tuning (PLAN-save-tuning step 4), the
part run.sh's card section delegates to.  Per policy: a fresh test copy of the run config (cardrun: its own log
and session folder under out/<policy>, the sessions folder wiped per policy), the policy's env in the test
config's "env" (the server folds it into the engine's environment), the agent-like replay (agent_replay.py -
same seed every policy, identical traffic), and then the plan's two figures plus the evidence:

  * writes: the process tree's /proc/<pid>/io write_bytes (the serve launcher and its descendants - the engine
    does the session writes; a FLOOR, the kernel's writeback of dirty pages lands on flusher threads and is not
    attributed to the writer) cross-checked against the session folder's own byte growth (exact, on disk);
  * time-to-first-token on returns: the replay's return_ttft (turn > 1 - the conversations coming back after
    their pause, the figure a dropped save costs);
  * the engine's own counts from the two logs: turn saves landed ("after its turn"), turn saves dropped
    ("dropped the turn save" / the folder's say lines) and the new sess_event=ckpt_use lines ("restore used").

    SAGUARO_TEST_EXE=<candidate build> python3 scratch/save-tuning/card_run.py --config <run config> --port 8391

run.sh card does exactly this for the policy list below (POLICIES, overridable with --policies); mangonel
(CUDA) and mortar (HIP) each run it with their candidate build.  One row per policy, printed and written to
out/table.json."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "card_tests"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cardrun          # noqa: E402
import agent_replay     # noqa: E402

# the policies the plan's step 4 compares (the chosen ones; --policies overrides the list).  Each is the test
# config's "env" addition - the server folds a config's env into the engine's environment, and every switch is
# off (today's behaviour) unless set, so "today" adds nothing.
POLICIES = {
    "today": {},
    "delay120": {"SAGUARO_TURN_SAVE_DELAY_S": "120"},
    "delay120reuse": {"SAGUARO_TURN_SAVE_DELAY_S": "120", "SAGUARO_CKPT_LIVE_REUSE": "1"},
    "evict": {"SAGUARO_TURN_SAVE": "0"},
    "min1024": {"SAGUARO_TURN_SAVE_MIN_TOKENS": "1024"},
    "budget64": {"SAGUARO_WRITE_BUDGET_GIB": "64"},
    "exitoff": {"SAGUARO_EXIT_SAVE": "0"},
}


def tree_pids(root: int) -> list:
    """The process tree rooted at `root` (the serve launcher): every pid whose ppid chain reaches it, from
    /proc/<pid>/stat (the comm field can hold spaces and parens: the fields after the last ')' are state,
    ppid, ...)."""
    ppid: dict = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat", "rb") as f:
                stat = f.read()
            fields = stat[stat.rindex(b")") + 2:].split()
            ppid[int(d)] = int(fields[1])
        except (OSError, ValueError, IndexError):
            continue
    kids: dict = {}
    for pid, pp in ppid.items():
        kids.setdefault(pp, []).append(pid)
    tree, stack = [], [root]
    while stack:
        p = stack.pop()
        tree.append(p)
        stack.extend(kids.get(p, []))
    return tree


def tree_write_bytes(root: int) -> tuple:
    """(sum of write_bytes over the tree rooted at `root`, the pids whose /proc/<pid>/io was readable).  A
    process's own commits to storage; the kernel's writeback of its dirty pages is not counted here - read the
    figure as a floor, the session folder's growth (folder_bytes) is the exact one."""
    total, readable = 0, []
    for p in tree_pids(root):
        try:
            with open(f"/proc/{p}/io") as f:
                for ln in f:
                    if ln.startswith("write_bytes:"):
                        total += int(ln.split()[1])
                        readable.append(p)
                        break
        except (OSError, ValueError):
            continue
    return total, readable


def folder_bytes(path: Path) -> int:
    """The session folder's bytes on disk now (the exact written figure: what the policy left behind)."""
    total = 0
    try:
        for p in Path(path).rglob("*"):
            try:
                if p.is_file():
                    total += p.stat().st_size
            except OSError:
                continue
    except OSError:
        return 0
    return total


def count_events(serve_log: str, engine_log: str) -> dict:
    """The engine's own session counts, from the two logs: the server turns the engine's INFO sess_event= lines
    into the plain lines in serve.log ("saved ... after its turn", "dropped the turn save", "restore used"),
    the folder's say() lines land in the engine's log ("turn save (...) dropped: ...")."""
    return {
        "turn_saved": serve_log.count("after its turn ("),
        "turn_dropped": serve_log.count("dropped the turn save") + engine_log.count(") dropped:"),
        "ckpt_use": serve_log.count("restore used "),
    }


def run_policy(name: str, cfg_path: Path, port: int, base: Path, replay: dict, python: str) -> dict:
    out = base / name
    if out.is_dir():
        shutil.rmtree(out)                      # a re-run starts with no saved conversations, as the house rule says
    out.mkdir(parents=True)
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    fam = cardrun.family_of(cfg)
    if fam != "qfn":
        print(f"  note: {name}: the config is a {fam} engine - the save-tuning switches are the Qwen engines' "
              f"(the row measures the config as it stands)", flush=True)
    try:
        cardrun.ensure_slot_dir(cfg, out)       # the config gains --session-dir out/sessions when it has none
    except ValueError as e:
        print(f"  note: {name}: {e}", flush=True)
    ensured = out / "config_ensured.json"
    ensured.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    tc_path, tc, exe = cardrun.write_test_config(ensured, out, port)
    env = dict(tc.get("env") or {})
    env.update(POLICIES[name])
    tc["env"] = env
    tc_path.write_text(json.dumps(tc, indent=1), encoding="utf-8")

    srv = cardrun.CardServer(tc_path, port, out, python=python)
    row = {"policy": name, "env": POLICIES[name], "exe": exe}
    print(f"[{name}] starting the test copy on :{port} (exe {exe})...", flush=True)
    srv.start()
    try:
        srv.wait_ready()
        io0, _ = tree_write_bytes(srv.proc.pid)
        fol0 = folder_bytes(out / "sessions")
        t0 = time.monotonic()
        rep = agent_replay.run_replay(port, on_request=lambda r: print(
            f"  [{name}] conv {r['conv']:2d} turn {r['turn']}: ttft {r['ttft_s']:.2f} s"
            + (f"  ERR {r['err']}" if r["err"] else ""), flush=True), **replay)
        wall = time.monotonic() - t0
        io1, pids = tree_write_bytes(srv.proc.pid)
        fol1 = folder_bytes(out / "sessions")
        ev = count_events(srv.read_serve_log(), srv.read_engine_log())
        row.update({"wall_s": round(wall, 1), "write_bytes_mib": round((io1 - io0) / (1 << 20), 1),
                    "io_pids": len(pids), "folder_mib": round((fol1 - fol0) / (1 << 20), 1),
                    "turn_saved": ev["turn_saved"], "turn_dropped": ev["turn_dropped"],
                    "ckpt_use": ev["ckpt_use"], "errors": rep["errors"],
                    "first_ttft": rep["first_ttft"], "return_ttft": rep["return_ttft"]})
        (out / "replay.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    finally:
        srv.stop()
    return row


def main(argv: list) -> int:
    ap = argparse.ArgumentParser(prog="scratch/save-tuning/card_run.py",
                                 description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, help="the run config JSON (read-only; a test copy is written per policy)")
    ap.add_argument("--port", type=int, default=8391, help="the port the test copies run on (one at a time)")
    ap.add_argument("--out", default="scratch/save-tuning/card", help="the run's folder (per-policy subfolders)")
    ap.add_argument("--policies", default=None, help="space-separated policy names (default: all of POLICIES)")
    ap.add_argument("--python", default=os.environ.get("PYTHON") or sys.executable,
                    help="the interpreter that runs serve.server (the box's venv)")
    for opt, kw in (("--convs", dict(type=int, default=12)), ("--turns", dict(type=int, default=3)),
                    ("--pause-min", dict(type=float, default=3.0)), ("--pause-max", dict(type=float, default=120.0)),
                    ("--seed", dict(type=int, default=7)), ("--max-tokens", dict(type=int, default=256)),
                    ("--tokens", dict(type=int, default=1500))):
        ap.add_argument(opt, **kw)
    a = ap.parse_args(argv[1:])
    if not Path(a.config).is_file():
        print(f"no such config: {a.config}", file=sys.stderr)
        return 2
    names = (a.policies or " ".join(POLICIES)).split()
    unknown = [n for n in names if n not in POLICIES]
    if unknown:
        print(f"unknown polic{'y' if len(unknown) == 1 else 'ies'}: {', '.join(unknown)}; known: "
              f"{', '.join(POLICIES)}", file=sys.stderr)
        return 2
    if not os.environ.get("SAGUARO_TEST_EXE"):
        print("note: SAGUARO_TEST_EXE is not set - the config's own exe runs (cardrun's rule: a PASS cannot be "
              "read as the candidate's unless the exe it started is named)", file=sys.stderr)
    base = Path(a.out)
    base.mkdir(parents=True, exist_ok=True)
    replay = dict(convs=a.convs, turns=a.turns, pause_min=a.pause_min, pause_max=a.pause_max, seed=a.seed,
                  max_tokens=a.max_tokens, tokens=a.tokens)
    rows = []
    for name in names:
        try:
            rows.append(run_policy(name, Path(a.config), a.port, base, replay, a.python))
        except Exception as e:                     # one policy failing does not end the run
            print(f"[{name}] FAILED: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            rows.append({"policy": name, "error": f"{type(e).__name__}: {e}"})
    print()
    print(f"{'policy':<14} {'write MiB':>10} {'folder MiB':>10} {'saved':>6} {'dropped':>8} {'ckpt_use':>8} "
          f"{'TTFT ret p50':>12} {'p95':>7} {'max':>7} {'wall s':>7}")
    for r in rows:
        if "error" in r:
            print(f"{r['policy']:<14} {'FAILED':>10}  {r['error'][:70]}")
            continue
        rt = r["return_ttft"]
        print(f"{r['policy']:<14} {r['write_bytes_mib']:>10.1f} {r['folder_mib']:>10.1f} {r['turn_saved']:>6} "
              f"{r['turn_dropped']:>8} {r['ckpt_use']:>8} {rt['p50']:>12.2f} {rt['p95']:>7.2f} {rt['max']:>7.2f} "
              f"{r['wall_s']:>7.0f}")
    print("write MiB: the tree's /proc/<pid>/io write_bytes (a floor - the kernel's writeback is not attributed "
          "to the writer); folder MiB: the session folder's growth (exact); TTFT: the returning turns' "
          "time-to-first-token (the figure a dropped save costs).")
    (base / "table.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"wrote {base / 'table.json'}")
    return 1 if any(r.get("errors") or "error" in r for r in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))