"""tools/config_names.py - the run configs' name family (1.2.2): a setup writes saguaro-<model>.json beside
saguaro.py; the older maya-<model>.json name is still found.  Everything that lists, names or looks up a config
goes through this one module: serve/models.py's list, serve/model_api.py's find_config and match_name,
saguaro.py's configs() and its --config path.

The rules (C122):
  - finding: both families, the new name first; a model present under both names is the new one (the old file is
    shadowed on the list, and the rename at the next start sets it aside as <old name>.shadowed - it must never
    later be renamed back over a deleted model; it stops being a maya-*.json and nothing loads it);
  - the display name: the file stem without its leading family name;
  - a written config is always named with the new family;
  - a path given as the old name after the rename (llama-swap, systemd, a run script) resolves to the new file:
    resolve() is the fallback, so the old path keeps working without symlinks (os.symlink is not dependable on
    Windows, where the configs and their run scripts live too).

The sidecars that live beside a config (<config>.shared-settings.json, <config>.turbo.json and, 1.3.5 on, the
server's conversation labels <config>.conv-sessions.json) are listed with it but are not configs; run-<stem>.sh /
.bat, <config>.prev, <stem>.log and <config>.json.bak-* move with it at the rename (they are the rename's,
serve/models.py's and tools/saguaro/migrate_configs.py's own files), and the rename sets a doubly named model's
old copy aside beside it as <old name>.json.shadowed.  A name alone is not the whole rule: list_configs reads
each candidate's content, and a json that carries neither the engine ("exe") nor its arguments ("args") is no
config whatever its name says - the sidecars and old copies are kept out that way too, and a sidecar of a name
not known here cannot reach an --update (12-09: the update took <config>.conv-sessions.json for a config and
died on its missing "exe")."""
from __future__ import annotations

import json
import re
from pathlib import Path

NEW = "saguaro-"                       # 1.2.2 on: the family a setup writes
OLD = "maya-"                          # what setups wrote before: still found, never written
SIDECAR_SUFFIXES = (".shared-settings.json", ".turbo.json", ".conv-sessions.json")
# a config file's own name, either family (serve/server.py checks a page's name with it)
CONFIG_NAME = re.compile(r"^(?:" + re.escape(NEW) + "|" + re.escape(OLD) + r")[^/\\]+\.json$")
GLOBS = (NEW + "*.json", OLD + "*.json")   # the new family first, everywhere a folder is searched
# files of the family's name that are not configs: --bench's machine-readable result beside saguaro.py
NOT_CONFIGS = ("saguaro-bench.json", "maya-bench.json")


def is_config_name(name) -> bool:
    """A folder entry's name as a config's own (either family), and not one of the sidecars beside it."""
    n = str(name or "")
    return bool(CONFIG_NAME.match(n)) and not n.endswith(SIDECAR_SUFFIXES) and n not in NOT_CONFIGS


def bare(stem) -> str:
    """A config stem's display name: its leading family name taken off, of either family."""
    s = str(stem)
    return s[len(NEW):] if s.startswith(NEW) else s[len(OLD):] if s.startswith(OLD) else s


def matches(stem, want) -> bool:
    """The name a request or a page gives (`want`, already trimmed of ":latest" / ".json") names this config stem?
    The whole stem, its display name, or the same name under the other family (an install that asks the API by the
    old name after the rename - the old name as the fallback)."""
    w, s = str(want or ""), str(stem)
    if not w:
        return False
    return w in (s, bare(s)) or bool(bare(w)) and bare(w) == bare(s)


def _is_config_content(p: Path) -> bool:
    """The file's own content says config: a JSON object carrying the engine ("exe") or its arguments ("args").
    Every file kept beside a config that is not one - the server's conversation labels, a settings copy, a stray
    json - carries neither.  Unreadable, not JSON or not an object: no config."""
    try:
        data = json.loads(p.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and ("exe" in data or "args" in data)


def list_configs(root) -> list:
    """The config files in a folder: both families, the new name winning over the old one of the same model, the
    sidecars beside them left out (by name - SIDECAR_SUFFIXES / NOT_CONFIGS - and by content: a json without the
    engine or its arguments is no config).  Unsorted; an unreadable folder is []."""
    try:
        found = [p for pat in GLOBS for p in Path(root).glob(pat)
                 if not p.name.endswith(SIDECAR_SUFFIXES) and p.name not in NOT_CONFIGS
                 and _is_config_content(p)]
    except OSError:
        return []
    seen_new = {bare(p.name.removesuffix(".json")) for p in found if p.name.startswith(NEW)}
    out = []
    for p in found:                                    # (found: the new family first; an old name only when its
        if not p.name.startswith(OLD) or bare(p.name.removesuffix(".json")) not in seen_new:   #  model has no new)
            out.append(p)
    return out


def locate(root, stem) -> Path:
    """The config file of this stem: the new name when it is there, the old name when only that is, and the new
    path to write to when neither is.  `stem` may be given under either family."""
    root = Path(root)
    b = bare(stem)
    for name in (NEW + b, OLD + b):
        if (root / f"{name}.json").is_file():
            return root / f"{name}.json"
    return root / f"{NEW + b}.json"


def note_paths(root, name) -> list:
    """The server's notes to saguaro.py (serve/models.py's SWITCH_FILE / DELETE_FILE): the paths a note can be
    read from, the new name first - a server from before the 1.2.2 rename wrote .maya-switch.json /
    .maya-delete.json and can leave one behind mid-restart.  Only the new name is ever written."""
    n = str(name)
    names = [n, ".maya-" + n[len(".saguaro-"):] if n.startswith(".saguaro-") else n]
    return [Path(root) / f for f in dict.fromkeys(names) if (Path(root) / f).is_file()]


def resolve(path) -> Path:
    """A config path that no longer exists under its old family name, where the file did move to the new one:
    the new path (--config maya-<model>.json after the rename: the path llama-swap or systemd was given keeps
    working).  Anything else comes back unchanged."""
    p = Path(path)
    if p.is_file() or not p.name.startswith(OLD):
        return p
    twin = p.with_name(NEW + p.name[len(OLD):])
    return twin if twin.is_file() else p


# The production engines the GM step covers (the plan p0-gm-per-engine item 1; VER-4: the GM gate holds for
# every production engine from P0, D-036) - maya_quants.family_of's names: "qfn" (Qwen4 / Qwen3.8-Flash-Next on
# saguaro-qfn, the old path's configs included), "deepseek" (DS4) and "glm" (GLM).  The other families the tree
# knows (hy4, ik2, ling, minimax) are not production engines here.
PRODUCTION_ENGINES = ("qfn", "deepseek", "glm")


def engine_of(cfg) -> str | None:
    """A config dict's engine family (maya_quants.family_of), None when the family cannot be read (the module
    is missing - the lazy import below - or the config is not a dict)."""
    if not isinstance(cfg, dict):
        return None
    try:
        import maya_quants
    except ImportError:
        return None
    try:
        return maya_quants.family_of(cfg)
    except Exception:   # noqa: BLE001 - a malformed config's family is no plan entry
        return None


def engine_plan(root, only=None) -> list:
    """[(family, path)] - the install's production engine configs (PRODUCTION_ENGINES), the most recently used
    per family, in the production order (qfn, deepseek, glm): the GM step's per-engine list (the plan
    p0-gm-per-engine item 1 - the long-ctx step runs once per production engine on the host, each named in the
    result).  `only` names one config (a path or a stem): the plan is that config alone, with its family - a
    non-production family included (the caller named it) - and [] when it is not there.  An unreadable folder
    or no config: []."""
    found = list_configs(root)
    if only is not None:
        want = str(only)
        try:
            want_path = Path(want).resolve()
        except (OSError, RuntimeError):
            want_path = None
        for p in found:
            # list_configs(root) names them relative to a relative root ("." - the gate's call): an absolute --config
            # path matches only by the resolved file, never by string
            if (str(p) == want or p.name == want or p.stem == want or bare(p.stem) == want
                    or (want_path is not None and p.resolve() == want_path)):
                fam = engine_of(_read(p)) or "?"
                return [(fam, p)]
        return []
    best: dict = {}
    for p in found:
        fam = engine_of(_read(p))
        if fam not in PRODUCTION_ENGINES:
            continue
        try:
            mtime = p.stat().st_mtime
        except OSError:
            continue
        if fam not in best or mtime > best[fam][0]:
            best[fam] = (mtime, p)
    return [(fam, best[fam][1]) for fam in PRODUCTION_ENGINES if fam in best]


def _read(p: Path):
    """A config's content as a dict, {} when it cannot be read (engine_plan's family lookup only)."""
    try:
        data = json.loads(p.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


if __name__ == "__main__":   # (the GM step's script asks the install for its per-engine plan)
    import argparse
    import sys

    ap = argparse.ArgumentParser(description="the install's production engine configs, one per engine family")
    ap.add_argument("--root", default=".", help="the install's folder (default: here)")
    ap.add_argument("--engine-plan", action="store_true",
                    help="print 'family<TAB>path' lines: the most recently used config per production engine "
                         "(qfn / deepseek / glm), in that order")
    ap.add_argument("--config", default=None,
                    help="with --engine-plan: one config (a path or a stem) - the plan is that config alone")
    a = ap.parse_args()
    if a.engine_plan:
        for fam, p in engine_plan(a.root, only=a.config):
            print(f"{fam}\t{p}")
        sys.exit(0)
    ap.error("nothing to do: pass --engine-plan")
