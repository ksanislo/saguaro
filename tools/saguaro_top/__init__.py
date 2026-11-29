"""tools/saguaro_top - Saguaro top: a btop-style terminal view of the engine's Monitor figures (CLI1).

It reads the engine server's own port (GET /metrics, GET /health; the API key from --key, a --config
file's "api_key", or SAGUARO_API_KEY), so it never wakes an unloaded model: those endpoints answer
from the server's own bookkeeping, the GPU stays parked.  Stdlib only.

    python3 -m tools.saguaro_top --port 8080
    python3 -m unittest tools.saguaro_top.test_caps tools.saguaro_top.test_render tools.saguaro_top.test_graphs
"""
