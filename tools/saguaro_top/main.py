"""tools/saguaro_top/main.py - the run loop (CLI1 step 4).

    python3 -m tools.saguaro_top [--host 127.0.0.1] [--port 8080 | --url http://host:port]
                                 [--key K | --config run.json | $SAGUARO_API_KEY]
                                 [--interval 1] [--colors truecolor|256|16|none]
                                 [--graph braille|block|ascii] [--vt100] [--once]

Every tick: GET /health then GET /metrics on the engine's own port - the server's bookkeeping
answers, the model is never woken.  A failed fetch keeps the last frame and marks it
"disconnected" in the state pill; the loop never crashes on a bad fetch.  Ctrl+C (or SIGTERM)
restores the terminal cleanly.
"""
from __future__ import annotations

import argparse
import sys
import time

from . import caps, fetch, render, screen, view


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="saguaro-top",
                                 description="a btop-style terminal view of the Saguaro engine's "
                                             "Monitor figures, read from its own port")
    ap.add_argument("--url", help="the engine's base URL (default http://HOST:PORT)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--key", help="the server's API key; beats --config and $SAGUARO_API_KEY")
    ap.add_argument("--config", help="the run config JSON to read its \"api_key\" from")
    ap.add_argument("--interval", type=float, default=1.0, help="refresh seconds (default 1)")
    ap.add_argument("--timeout", type=float, default=4.0, help="fetch timeout seconds")
    ap.add_argument("--colors", choices=caps.COLOR_LEVELS, help="force a colour level")
    ap.add_argument("--graph", choices=caps.GRAPH_MODES, help="force a graph mode")
    ap.add_argument("--vt100", action="store_true",
                    help="vintage terminal: no colour, ascii graphs, VT100 escape codes only")
    ap.add_argument("--once", action="store_true", help="print one frame and exit (for scripts)")
    return ap.parse_args(argv)


def run(args: argparse.Namespace) -> int:
    base = (args.url or f"http://{args.host}:{args.port}").rstrip("/")
    key = fetch.pick_key(args.key, args.config)
    c = caps.detect(colors=args.colors, graph=args.graph, vt100=args.vt100)
    rend = render.Renderer(c.color_level, vt100=c.vt100)

    state = {"health": None, "metrics": None, "error": None}

    def fetch_tick() -> None:
        try:
            state["health"] = fetch.get_json(base + "/health", key, args.timeout) or state["health"]
            state["metrics"] = fetch.get_json(base + "/metrics", key, args.timeout) or state["metrics"]
            state["error"] = None
        except fetch.FetchError as e:
            state["error"] = str(e)

    def frame(size: tuple[int, int]) -> list[str]:
        w, h = size
        return view.build(state["metrics"], state["health"], rend, c.graph, w, h, state["error"])

    if args.once:
        fetch_tick()
        import shutil
        sys.stdout.write("\n".join(frame(shutil.get_terminal_size((80, 24)))) + "\n")
        return 1 if state["error"] else 0

    scr = screen.Screen(sys.stdout, vt100=c.vt100)
    scr.start()
    try:
        while True:
            started = time.monotonic()
            fetch_tick()
            scr.draw(frame(scr.size()))
            nap = args.interval - (time.monotonic() - started)
            if nap > 0:
                time.sleep(nap)
    except KeyboardInterrupt:
        return 0
    finally:
        scr.stop()
        sys.stdout.write("\n")


def main(argv=None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
