"""serve/families/host_port.py - the shared shape of an old line engine's port onto the model host
(saguaro-model): what is the same for every family lives here, and a family module (serve/families/glm.py,
ds4.py, hy4.py, mm3.py - serve/qfn_host.py and serve/families/ling.py are the pattern) is its own tables and its
own reading of them (PLAN-ports-server-144).

One switch per family, SAGUARO_<NAME>_HOST (in the config's "env", or in the shell): not set, the old program
serves - the plan's default until the card tests pass (the family's DEFAULT_HOST is the one constant that flips
it); 0: the old program; 1: the model host or no start.  On a Mac or Windows the old program serves unless asked.
=1 where this install's saguaro-model does not carry the family (installs do not build it: saguaro.py's
HOST_PAIRED) is no start either: the refusal says so in plain words, with the way back beside it, instead of
starting a host that fails inside the engine (small-fixes2-144 item 5).
Port.to_host() gives the model-host config that serve/model_host.py starts, from the same file the old engine is
started from: every engine option the config makes is either the host's (a key of the model-host config), the
engine's own (an environment variable the family's engine reads wherever it runs), the host's own way (a note
beside it, never a silent drop), or refused by name.  A layout the host does not run yet falls back to the old
program with one log line (Port.served), unless the switch asks for the host: then the refusal stands.

The contract serve/server.py's one loop reads off every family module: SWITCH, PROGRAM, SHOWN, WAY_BACK,
DEFAULT_HOST, wanted(cfg), served(cfg, args).

CPU only; no GPU, no engine, no card.
"""
from __future__ import annotations

import mmap
import os
import re
import sys
from pathlib import Path


def switch(cfg: dict, name: str) -> str:
    """The switch as set: "1", "0", or "" (not set)."""
    v = str((cfg.get("env") or {}).get(name, os.environ.get(name, ""))).strip()
    return v if v in ("", "1") else "0"


def carries(exe, marker: bytes, cache: dict) -> bool:
    """Whether this saguaro-model was built with the family (read from the file, nothing is started)."""
    try:
        st = os.stat(exe)
        key = (str(exe), st.st_mtime_ns, st.st_size)
        if key not in cache:
            with open(exe, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
                cache[key] = m.find(marker) >= 0
        return cache[key]
    except (OSError, ValueError):
        return False


def host_exe(cfg: dict, name: str) -> str:
    """saguaro-model of the same install: build/saguaro-model beside the engine ("host_exe" names another)."""
    if cfg.get("host_exe"):
        return str(cfg["host_exe"])
    exe = Path(str(cfg["exe"]))
    model = "saguaro-model.exe" if exe.suffix == ".exe" else "saguaro-model"
    for d in (exe.parent, exe.parent.parent):
        if (d / model).is_file():
            return str(d / model)
    raise ValueError(f"{name}=1 needs {model} in {exe.parent} (run setup again, or name it as \"host_exe\")")


def cards(cfg: dict) -> list:
    """The config's "gpu" as a list: 2, "0,2" or [0, 2]; without one, empty (the engine's own card 0)."""
    g = cfg.get("gpu")
    if g is None or g == "":
        return []
    items = g if isinstance(g, (list, tuple)) else str(g).split(",")
    return [int(str(x)) for x in items if str(x).strip()]


def options(args: list) -> dict:
    """--name -> its value (True: none); the engine's short spellings (-m) ride too."""
    out, i = {}, 0
    args = [str(a) for a in args]
    while i < len(args):
        k = args[i]
        i += 1
        if not (k.startswith("--") or (len(k) == 2 and k.startswith("-"))):
            raise ValueError(f"the config's args hold {k!r} where an option is expected")
        out[k] = True
        if i < len(args) and not re.match(r"-{1,2}[a-zA-Z]", args[i]):
            out[k] = args[i]
            i += 1
    return out


def whole(key: str, v):
    try:
        return int(v)
    except (TypeError, ValueError):
        raise ValueError(f"{key} {v}: a whole number is expected") from None


class Port:
    """One old line engine's port onto the model host.  The family module builds it with the family's tables:

    family        the model host's family name (the config's "family"; the C++ registration's)
    inst_family   the installer record's family name, when it differs ("deepseek" for "ds4", "minimax" for "mm3")
    program       the old engine's program (the fallback log line's name)
    shown         the model's name for the load's line ("serves this <shown> config")
    carries       the marker line app/model_host/main.cpp prints in a build with the family's SAGUARO_HOST_<NAME>=ON
    exe_prefixes  the engine's file names that are this family (plus exe_equals for the old bare names)
    exe_equals    exact engine file names that are this family (the pre-rename "maya")
    host_way      option -> what stands there instead (one note at the start, never a silent drop)
    refused       option -> why the host does not do it (refused by name, never dropped)
    refused_env   environment names that are not on the host yet (set and not "0": refused by name)
    ignored_env   the old serve loop's environment names (set: named as without effect)
    pack_flags    the engine's pack options, in the order the engine's parse would take them

    translate() is the family's own reading (see serve/families/glm.py); everything around it is here.
    """

    def __init__(self, *, family, program, shown, carries, switch_name, exe_prefixes=(), exe_equals=(),
                 inst_family=None, host_way=None, refused=None, refused_env=(), ignored_env=frozenset(),
                 pack_flags=("--pack",), backends=("cuda", "hip")):
        self.family = family
        self.inst_family = inst_family or family
        self.program = program
        self.shown = shown
        self.carries = carries
        self.name = switch_name
        self.exe_prefixes = tuple(exe_prefixes)
        self.exe_equals = frozenset(exe_equals)
        self.host_way = dict(host_way or {})
        self.refused = dict(refused or {})
        self.refused_env = tuple(refused_env)
        self.ignored_env = frozenset(ignored_env)
        self.pack_flags = tuple(pack_flags)
        self.backends = tuple(backends)
        self._carries: dict = {}

    # -- the switch and the carries marker ----------------------------------------------------------
    def switch(self, cfg: dict) -> str:
        return switch(cfg, self.name)

    def is_cfg(self, cfg: dict) -> bool:
        """Whether this config is the family's (the installer record's family, or the engine's own name)."""
        if (cfg.get("installer") or {}).get("family") == self.inst_family:
            return True
        exe = str(cfg.get("exe") or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
        if exe.endswith(".exe"):
            exe = exe[:-4]
        return exe.startswith(self.exe_prefixes) or exe in self.exe_equals

    def carries_exe(self, exe) -> bool:
        return carries(exe, self.carries, self._carries)

    def host_exe(self, cfg: dict) -> str:
        return host_exe(cfg, self.name)

    def wanted(self, cfg: dict, default_host: bool) -> bool:
        """Whether the model host serves this config."""
        if not self.is_cfg(cfg):
            return False
        if sys.platform == "darwin" or cfg.get("backend") in ("metal", "intel"):
            return False
        v = self.switch(cfg)
        if v:
            return v == "1"
        if not default_host:
            return False                       # (the plan: the default stays the old program until the card tests pass)
        if sys.platform == "win32" or cfg.get("backend", "cuda") not in self.backends:
            return False
        try:
            return self.carries_exe(self.host_exe(cfg))
        except ValueError:                     # (no saguaro-model here)
            return False

    def served(self, cfg: dict, args, default_host: bool) -> tuple[dict, str]:
        """(the config the server starts, why the old program serves it although the model host is wanted - or "").
        `args`: the engine options, or a function giving them.  A config the host does not serve goes to the old
        program, unless the switch asks for the host: then ValueError.  The switch's =1 where this install's
        saguaro-model does not carry the family (installs do not build it: saguaro.py's HOST_PAIRED) is refused here
        in plain words - with the way back beside it - rather than started to fail inside the engine
        (small-fixes2-144 item 5)."""
        if not self.wanted(cfg, default_host):
            return cfg, ""
        if self.switch(cfg) == "1":
            exe = self.host_exe(cfg)          # (ValueError: no saguaro-model here - plain, with the way back)
            if not self.carries_exe(exe):
                raise ValueError(f"{self.name}=1 asks for the model host, but this install's saguaro-model "
                                 f"({exe}) was not built with the {self.family} family")
        try:
            return self.to_host(cfg, args() if callable(args) else args), ""
        except ValueError as e:
            if self.switch(cfg) == "1":
                raise
            return cfg, str(e)

    # -- the translation ------------------------------------------------------------------------------
    def take(self, opts: dict, *names):
        """The value of the last of `names` the args carry (the engine's parse takes the last), popped."""
        got = None
        for k in [k for k in opts if k in names]:       # (the args' own order)
            got = opts.pop(k)
        if got is True:
            raise ValueError(f"the config's args carry {names[-1]} without its value")
        return got

    def refuse(self, why: str):
        raise ValueError(f"{why} - start with {self.name}=0")

    def base(self, cfg: dict, opts: dict, way: list) -> dict:
        """The reading every port shares: the pack, the context, the cards, the conversations at once, and the
        flags the host does in its own way.  Returns the host-config updates; `way` gathers the notes."""
        pack = self.take(opts, *self.pack_flags)
        if not isinstance(pack, str) or not pack:
            raise ValueError(f"the config's args have no {self.pack_flags[0]}: the model host reads the pack")
        out = {"engine": "model-host", "exe": self.host_exe(cfg), "family": self.family, "pack": pack,
               "session_dir": str(cfg.get("session_dir") or (Path(pack).parent / self.program / "host"))}
        ctx = self.take(opts, "--max-context", "--ctx")
        if ctx is not None:
            out["max_context"] = whole("--max-context", ctx)
        n = self.take(opts, "--gpus", "--device")
        if isinstance(n, str):
            n = len([x for x in n.split(",") if x.strip()])
        elif n is None:
            n = len(cards(cfg)) or 1
        out["devices"] = list(range(int(n)))
        par = self.take(opts, "--parallel")
        if isinstance(par, str):
            out["parallel"] = whole("--parallel", par)
        # (two-chats-default-144: neither the args nor the config's own "parallel" named one, the key is left as
        # the config has it - absent or null - and the host's own default decides: two chats where the plan has
        # room for two at the full context, else one, said in ONE start line.  A config's value always wins.)
        for k in self.host_way:
            if opts.pop(k, None) is not None:
                way.append(f"{k}: {self.host_way[k]}")
        return out

    def to_host(self, cfg: dict, args: list) -> dict:
        """The model-host config for the family's old config whose engine options are `args`; ValueError names
        what the host does not do (served()'s fallback then says so in one line)."""
        opts = options(args)
        env = {str(k): str(v) for k, v in (cfg.get("env") or {}).items()}
        var = lambda k: str(env.get(k, os.environ.get(k, ""))).strip()  # noqa: E731
        for k in self.refused_env:
            if var(k) not in ("", "0"):
                self.refuse(f"{k} is not served by the model host yet")
        way: list[str] = []
        updates, notes = self.translate(cfg, opts, env, var, way)
        if opts:
            named = "; ".join(f"{k} ({self.refused[k]})" if k in self.refused else k for k in sorted(opts))
            raise ValueError(f"not served by the model host yet: {named} - start with {self.name}=0")
        out = {k: v for k, v in cfg.items() if k not in ("args", "user_args")}
        out.update(updates)
        out["env"] = dict(env, **{self.name: "1"})
        out["host_notes"] = sorted(way) + notes
        out["host_ignored"] = sorted(k for k in self.ignored_env if var(k))
        return out

    def translate(self, cfg: dict, opts: dict, env: dict, var, way: list) -> tuple[dict, list]:
        """The family's own reading: its options into the host's keys, its value-dependent flags, its engine's
        environment.  Returns (the host-config updates, the notes that are not "its own way" lines).  Every option
        left in `opts` is refused by name (to_host), never dropped in silence."""
        raise NotImplementedError