"""tools/test_setup_matrix144.py - setup-hunt-144: the setup on machines we do not own.

tools/test_setup*.py fake a machine; this runs the WHOLE non-interactive setup (maya.set_up_qfn, --yes) for the
matrix the plan names and that no test had seen: one 8 GB card, 6 GB, two unequal cards, a card with a display on
it, no card, 16 / 32 / 64 GB RAM, a disk with 20 GB free, no network in the middle of a download, a partly
downloaded model, a path with a space, a user without a home folder, an old CUDA, GCC 11, Python 3.9.  For each:
does it end with a config that starts, or with one plain sentence that says what is missing and what to do?  A
traceback, a silent wrong choice or a config that cannot start is a fault.

The machine is faked where the plan's rows live: nvidia-smi's answer (S.out), the RAM (mem_gb), the CUDA toolkit
(nvcc_candidates + S.nvcc_version), the compiler (g++'s answer), the disk (shutil.disk_usage), the home folder
(HOME) and the network (S.download, curl).  The engine build, the pack and the downloads' sizes are stepped
around as the other setup tests step them; the PC check, the choices, the files step, the config writer and the
plan check all run for real.  No GPU, no network: every command that would reach one is answered here.

    python -m unittest tools.test_setup_matrix144 -v
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import atexit
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import saguaro as maya  # noqa: E402
from tools.test_setup_qfn import args  # noqa: E402  (the setup's argument shape)
from tools.test_setup_plan import fake_engine, FAKE_PLAN  # noqa: E402  (the fake --plan engine)

# (a test that leaves ROOT as the checkout keeps the model state it writes in a scratch folder, not <checkout>/var)
_real_state, _scratch = maya.install_state, tempfile.mkdtemp()
atexit.register(shutil.rmtree, _scratch, ignore_errors=True)   # (the module's scratch folder: gone when the run ends)


def _scratch_state(model_dir, old=None):
    if maya.ROOT == ROOT:
        return Path(_scratch) / Path(model_dir).name
    return _real_state(model_dir, old)


maya.install_state = _scratch_state


def smi_line(index, name, mem_mib, cc, used=0, driver="580.95.05", bus=None, disp="Disabled"):
    """One nvidia-smi row as setup.gpus() reads it (memory in MiB, compute_cap dotted, display_active last)."""
    return (f"{index}, {name}, {mem_mib}, {used}, {cc}, {driver}, "
            f"{bus or f'00000000:{index + 1:02X}:00.0'}, {disp}")


def nv(index, name, gb, cc="89", disp="Disabled"):
    """A card as the tests hand cards around."""
    return {"index": index, "name": name, "vram_gb": float(gb), "arch": cc, "driver": "580.95.05",
            "pci": f"00000000:{index + 1:02X}:00.0", "unified_memory": False, "display": disp == "Enabled"}


RTX4060 = ("NVIDIA GeForce RTX 4060", 8, "8.9")
RTX4060_TI = ("NVIDIA GeForce RTX 4060 Ti", 16, "8.9")


class _Disk:
    """shutil.disk_usage's answer on a disk with `free_gb` free."""

    def __init__(self, free_gb):
        self.total = self.used = int(free_gb * 1e9)
        self.free = int(free_gb * 1e9)


class Matrix(unittest.TestCase):
    """The whole non-interactive setup on a faked machine: every row of the plan's matrix is a test here."""

    def run_setup(self, *, cards, ram=96.0, nvcc_version=(12, 8), gcc=13,
                  gpp="g++ (Ubuntu 11.4.0 11.4.0) 11.4.0", models_dir=None, free_gb=None,
                  download_model=False, files="present", cut_download=False, home=None,
                  context=None, quant="ud-q4_k_xl", gpus=None, root_space=False, models_name=None,
                  nvcc=None, no_nvcc=False):
        """Runs maya.set_up_qfn end to end (--yes, no questions) on the faked machine.

        Returns (the config path or None, the setup's output, the exit code or None).  A refusal is the
        (None, output, 1) the fail() line ends with; a setup that stops without a refusal (nothing downloaded)
        is (None, output, None).  self.last_root is the faked install folder (ROOT)."""
        tmp = Path(tempfile.mkdtemp(prefix=("mat rix-" if root_space else "matrix-")))
        self.addCleanup(shutil.rmtree, tmp, True)
        self.last_root = tmp
        models = Path(models_dir) if models_dir else tmp / (models_name or "models")
        out = io.StringIO()
        a = args(model=maya.QFN, qfn_quant=quant, backend="cuda", yes=True, models_dir=str(models),
                 context=context, download_model=download_model, gpus=gpus, nvcc=nvcc)

        nvcc = tmp / "cuda" / "bin" / "nvcc"
        nvcc.parent.mkdir(parents=True)
        nvcc.write_text("#!/bin/sh\nexit 0\n")
        nvcc.chmod(0o755)
        engine = fake_engine(tmp / "build" / "qfn", source=FAKE_PLAN)

        real_out = maya.S.out
        real_which = shutil.which

        def fake_out(cmd, *ca, **ka):
            c0 = str(cmd[0])
            if c0.endswith("nvidia-smi"):
                return "\n".join(smi_line(i, c["name"], int(c["vram_gb"] * 1024), c["arch"],
                                          disp="Enabled" if c.get("display") else "Disabled")
                                 for i, c in enumerate(cards))
            if c0.endswith("g++"):
                return gpp
            return real_out(cmd, *ca, **ka)

        def fake_which(name, *ca, **ka):
            if name == "g++":
                return "/usr/bin/g++"
            if name == "curl" and (cut_download or free_gb is not None):
                return None                      # (the download rows: Python does the fetching, faked below)
            return real_which(name, *ca, **ka)

        def fake_files_step(a2, d, quant_):
            m = maya.qfn_entry(quant_)
            d = Path(d)
            d.mkdir(parents=True, exist_ok=True)
            got = []
            for n in m["files"]:
                f = d / n
                if not f.exists():
                    f.write_bytes(b"\0" * 1024)
                got.append(f)
            return got

        def fake_pack_step(a2, d, files_, llama):
            pack = Path(d) / "pack"
            (pack / "tokenizer").mkdir(parents=True, exist_ok=True)
            for f in ("index.txt", "native_experts.txt", "dense.bin", "tokenizer/vocab.json",
                      "tokenizer/chat_template.jinja"):
                (pack / f).write_text("x")
            return pack

        def fake_download(url, dst, what=None, headers=None):
            Path(dst).parent.mkdir(parents=True, exist_ok=True)
            Path(dst).write_bytes(b"x" * 2048)          # (the connection cut mid-body: a fraction arrives)

        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(maya.S, "UI", None))
        stack.enter_context(patch("sys.stdout", new=out))
        stack.enter_context(patch.object(maya, "ROOT", tmp))
        stack.enter_context(patch.object(maya, "mem_gb", lambda: (ram, ram)))
        stack.enter_context(patch.object(maya.S, "ram_gb", lambda: ram))
        stack.enter_context(patch.object(maya.S, "unified_memory_pci_ids", lambda: set()))
        stack.enter_context(patch.object(maya.S, "cuda_integrated_pci", lambda: {}))
        stack.enter_context(patch.object(maya.S, "out", side_effect=fake_out))
        stack.enter_context(patch.object(maya.shutil, "which", side_effect=fake_which))
        stack.enter_context(patch.object(maya, "nvcc_candidates", lambda: [] if no_nvcc else [str(nvcc)]))
        stack.enter_context(patch.object(maya.S, "nvcc_version", lambda c: nvcc_version))
        stack.enter_context(patch.object(maya, "gcc_major", lambda: gcc))
        stack.enter_context(patch.object(maya, "gpp_versions", lambda: []))
        stack.enter_context(patch.object(maya, "qfn_cpu_info", lambda: {"sockets": 1, "cores": 8}))
        stack.enter_context(patch.object(maya, "qfn_exe", lambda: engine))
        stack.enter_context(patch.object(maya, "tools_step",
                                         lambda *x, **k: (tmp / "llama").mkdir(exist_ok=True) or tmp / "llama"))
        stack.enter_context(patch.object(maya, "build_step", lambda *x, **k: {"lib_dirs": []}))
        stack.enter_context(patch.object(maya, "qfn_pack_step", side_effect=fake_pack_step))
        if files == "present":
            stack.enter_context(patch.object(maya, "qfn_files_step", side_effect=fake_files_step))
        if cut_download:
            stack.enter_context(patch.object(maya.S, "download", side_effect=fake_download))
        if free_gb is not None:
            stack.enter_context(patch("shutil.disk_usage", lambda p: _Disk(free_gb)))
        if home is not None:
            stack.enter_context(patch.dict(os.environ, {"HOME": str(home)}))

        try:
            cfg = maya.set_up_qfn(a, {})
        except SystemExit as e:
            return None, out.getvalue(), e.code
        return cfg, out.getvalue(), None

    def assert_plain_stop(self, text, *words):
        """One plain sentence that says what is missing and what to do: a fail() line, the words named, and no
        traceback anywhere."""
        self.assertNotIn("Traceback", text)
        self.assertIn("[X]", text)
        for w in words:
            self.assertIn(w, text)

    def assert_starts(self, cfg, text):
        """The run ended with a config that starts: written, readable, the planner accepted it."""
        self.assertIsNotNone(cfg, text[-2000:])
        data = json.loads(Path(cfg).read_text())
        self.assertTrue(data.get("exe"), "the config names its engine")
        self.assertTrue(data.get("args"), "the config carries its arguments")
        self.assertIn("the planner says this config fits this machine", text)


# ------------------------------------------------------------------------------------------------ the cards

class Cards(Matrix):
    """One 8 GB card, 6 GB, two unequal cards, a card with a display on it, no card."""

    def test_one_8_gb_card_gets_a_config_that_starts(self):
        cfg, text, code = self.run_setup(cards=[nv(0, *RTX4060)])
        self.assertIsNone(code, text[-2000:])
        self.assert_starts(cfg, text)
        self.assertNotIn("cannot run", text)                # (8 GB is above the 6.03 GB minimum: slow, not refused)
        self.assertIn("below the layout", text)             # (the slow PC is told, never silently chosen)
        self.assertIn("scales this layout down", text)

    def test_a_6_gb_card_stops_with_one_plain_sentence(self):
        cfg, text, code = self.run_setup(cards=[nv(0, "NVIDIA GeForce GTX 1660", 6)])
        self.assertIsNone(cfg)
        self.assertEqual(code, 1)
        self.assert_plain_stop(text, "cannot run", "6 GB", "6.0 GB")
        self.assertIn("a PC with more RAM / VRAM, or another model", text)   # (the way out beside the numbers)

    def test_two_unequal_cards_take_the_peer_tier(self):
        """24 GB + 8 GB, both cards given: the engine's expert-cache tier (--peer-device), not a layer split -
        and the config that starts.  (Left to the picker alone the 24 GB card is taken: best_gpus' one-big-card
        rule - a choice the report says.)"""
        pair = [nv(0, "NVIDIA GeForce RTX A5000", 24.0, cc="86"), nv(1, "NVIDIA GeForce RTX 2070", 8.0, cc="75")]
        cfg, text, code = self.run_setup(cards=pair, gpus="0,1")
        self.assertIsNone(code, text[-2000:])
        self.assert_starts(cfg, text)
        a = json.loads(Path(cfg).read_text())["args"]
        self.assertIn("--peer-device", a)
        self.assertNotIn("--layer-split", a)

    def test_two_unequal_cards_left_to_the_picker_take_the_bigger_one(self):
        pair = [nv(0, "NVIDIA GeForce RTX A5000", 24.0, cc="86"), nv(1, "NVIDIA GeForce RTX 2070", 8.0, cc="75")]
        cfg, text, code = self.run_setup(cards=pair)
        self.assertIsNone(code, text[-2000:])
        self.assert_starts(cfg, text)
        self.assertEqual(json.loads(Path(cfg).read_text())["gpu"], [0])

    def test_a_card_with_a_display_on_it_keeps_the_desktop_room(self):
        cfg, text, code = self.run_setup(cards=[nv(0, *RTX4060, disp="Enabled")])
        self.assertIsNone(code, text[-2000:])
        self.assert_starts(cfg, text)
        a = json.loads(Path(cfg).read_text())["args"]
        self.assertEqual(a[a.index("--vram-reserve-mib") + 1], "1536")   # (the small card with the desktop: 1536)

    def test_no_card_stops_with_one_plain_sentence(self):
        cfg, text, code = self.run_setup(cards=[])
        self.assertIsNone(cfg)
        self.assertEqual(code, 1)
        self.assert_plain_stop(text, "no NVIDIA GPU found", "driver")


# ------------------------------------------------------------------------------------------------ the RAM

class Ram(Matrix):
    """16 / 32 / 64 GB of RAM on a 16 GB card: over the 15.9 GB minimum, under the measured layout - the scaled
    config that starts, with the slow layout said, never a refusal and never a traceback."""

    def test_16_gb_ram(self):
        self.row(16.0)

    def test_32_gb_ram(self):
        self.row(32.0)

    def test_64_gb_ram(self):
        self.row(64.0)

    def row(self, ram):
        cfg, text, code = self.run_setup(cards=[nv(0, *RTX4060_TI)], ram=ram)
        self.assertIsNone(code, text[-2000:])
        self.assert_starts(cfg, text)
        a = json.loads(Path(cfg).read_text())["args"]
        self.assertIn("--kv-resident", a)                    # (the scaled layout: written, and it starts)
        self.assertIn("below the layout", text)              # (the thin RAM is said, never silently chosen)
        self.assertIn("scales this layout down", text)


# ------------------------------------------------------------------------------------------------ the disk, the network, the model files

class DisksAndDownloads(Matrix):
    """A disk with 20 GB free, no network in the middle of a download, a partly downloaded model."""

    def test_a_disk_with_20_gb_free_stops_with_one_plain_sentence(self):
        cfg, text, code = self.run_setup(cards=[nv(0, *RTX4060)], files="absent", free_gb=20.0)
        self.assertIsNone(cfg)
        self.assertEqual(code, 1)
        self.assert_plain_stop(text, "not enough free space", "--models-dir")

    def test_a_download_cut_mid_body_stops_with_one_plain_sentence(self):
        """--download-model, the connection cut after a fraction of a shard: the file after the download is
        named with its byte count and what to do - not a traceback, not a silent half file taken as done."""
        cfg, text, code = self.run_setup(cards=[nv(0, *RTX4060)], files="absent", free_gb=500.0,
                                         download_model=True, cut_download=True)
        self.assertIsNone(cfg)
        self.assertEqual(code, 1)
        self.assert_plain_stop(text, "after the download", "bytes")

    def test_a_partly_downloaded_model_is_offered_resumable_and_stops_cleanly(self):
        """A shard on disk at the wrong size: not taken as done - offered again (resumable), and with --yes the
        setup stops plainly saying nothing was downloaded and what to run."""
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        self.addCleanup(shutil.rmtree, tmp, True)
        models = tmp / "models"
        d = models / maya.qfn_entry("ud-q4_k_xl")["name"]
        d.mkdir(parents=True)
        (d / next(iter(maya.qfn_entry("ud-q4_k_xl")["files"]))).write_bytes(b"\0" * 1000)
        cfg, text, code = self.run_setup(cards=[nv(0, *RTX4060)], files="absent", models_dir=str(models),
                                         free_gb=500.0)
        self.assertIsNone(cfg)
        self.assertIsNone(code)                              # (a clean stop, not a refusal with an exit code)
        self.assertNotIn("Traceback", text)
        self.assertIn("Nothing was downloaded", text)

    def test_a_complete_but_damaged_file_is_refused_by_its_sha256(self):
        """The file whole by size but not by content (a download finished by an older setup): the published
        sha256 says so in one plain line."""
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        self.addCleanup(shutil.rmtree, tmp, True)
        models = tmp / "models"
        entry = maya.qfn_entry("ud-q4_k_xl")
        d = models / entry["name"]
        d.mkdir(parents=True)
        for n in entry["files"]:
            (d / n).write_bytes(b"\0" * 4096)
        small = {**entry, "files": {n: 4096 for n in entry["files"]},
                 "sha256": {n: "0" * 64 for n in entry["files"]}, "download_gb": 0.01}
        out = io.StringIO()
        with patch.object(maya, "qfn_entry", lambda q, _e=small: _e), \
                patch.object(maya.S, "UI", None), patch("sys.stdout", new=out):
            with self.assertRaises(SystemExit):
                maya.qfn_files_step(args(gguf_dir=None, yes=True), d, "ud-q4_k_xl")
        text = out.getvalue()
        self.assertNotIn("Traceback", text)
        self.assertIn("[X]", text)
        self.assertIn("sha256 does not match", text)


class CutServer(BaseHTTPRequestHandler):
    """A server that answers with a Content-Length and then cuts the body after 2 KiB, every time."""

    payload = bytes(range(256)) * 64          # (16 KiB)

    def log_message(self, *args):
        pass

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Length", str(len(self.payload)))
        self.end_headers()

    def do_GET(self):
        self.send_response(200)               # (the Range ignored: every try restarts and cuts at the same place)
        self.send_header("Content-Length", str(len(self.payload)))
        self.end_headers()
        self.wfile.write(self.payload[:2048])
        self.wfile.flush()
        self.close_connection = True


class DownloadCut(unittest.TestCase):
    """setup.download's own mid-body cut: the resumable tries end in one plain line, never a traceback and
    never a half file marked done."""

    def test_a_cut_connection_ends_in_one_plain_line(self):
        import setup as S
        srv = ThreadingHTTPServer(("127.0.0.1", 0), CutServer)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (srv.shutdown(), srv.server_close()))
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        self.addCleanup(shutil.rmtree, tmp, True)
        said = []

        def boom(msg, hint=None, end=None):
            said.append((msg, hint))
            raise SystemExit(1)

        with patch.object(S, "fail", boom), patch.object(S, "ok"), patch.object(S, "warn"), \
                patch.object(S, "progress"), patch.multiple(S, DL_STALL_S=2, DL_RETRY_S=0):
            with self.assertRaises(SystemExit):
                S.download(f"http://127.0.0.1:{srv.server_address[1]}/model.gguf", tmp / "model.gguf",
                           what="the model")
        self.assertEqual(len(said), 1)
        msg, hint = said[0]
        self.assertNotIn("Traceback", msg + (hint or ""))
        self.assertIn("could not finish downloading", msg)
        self.assertIn("2,048 bytes on disk", msg)
        self.assertIn("16,384", msg)
        self.assertFalse(S.done(tmp / "model.gguf"))


# ------------------------------------------------------------------------------------------------ the folder, the home, the toolchain, the compiler, Python

class FoldersAndToolchains(Matrix):
    """A path with a space, a user without a home folder, an old CUDA, GCC 11, Python 3.9."""

    def test_a_path_with_a_space_gets_a_config_that_starts(self):
        cfg, text, code = self.run_setup(cards=[nv(0, *RTX4060)], models_name="my models dir",
                                         root_space=True)
        self.assertIsNone(code, text[-2000:])
        self.assert_starts(cfg, text)
        data = json.loads(Path(cfg).read_text())
        self.assertIn(" ", data["args"][data["args"].index("--pack") + 1])   # (the path with its space)
        run = self.last_root / f"run-{Path(cfg).stem}.sh"
        self.assertTrue(run.is_file())                       # (the start script: written)
        body = run.read_text()
        self.assertIn(f"cd '{self.last_root}'", body)        # (the install folder quoted: shlex.quote's answer)

    def test_a_user_without_a_home_folder_still_gets_a_config(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        self.addCleanup(shutil.rmtree, tmp, True)
        cfg, text, code = self.run_setup(cards=[nv(0, *RTX4060)], home=tmp / "no-such-home")
        self.assertIsNone(code, text[-2000:])
        self.assert_starts(cfg, text)

    def test_an_old_cuda_toolkit_stops_with_one_plain_sentence(self):
        cfg, text, code = self.run_setup(cards=[nv(0, *RTX4060)], nvcc_version=(11, 8))
        self.assertIsNone(cfg)
        self.assertEqual(code, 1)
        self.assert_plain_stop(text, "cannot build for these GPUs", "CUDA 12.0 or newer")

    def test_no_cuda_toolkit_at_all_stops_with_one_plain_sentence(self):
        cfg, text, code = self.run_setup(cards=[nv(0, *RTX4060)], no_nvcc=True)
        self.assertIsNone(cfg)
        self.assertEqual(code, 1)
        self.assert_plain_stop(text, "nvcc) is not installed", "CUDA 12.0 or newer")
        self.assertIn("cuda-toolkit", text)                    # (the install hint, as every other toolkit line has)

    def test_an_nvcc_that_does_not_say_its_version_stops_with_one_plain_sentence(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        self.addCleanup(shutil.rmtree, tmp, True)
        nvcc = tmp / "nvcc"
        nvcc.write_text("#!/bin/sh\nexit 0\n")
        nvcc.chmod(0o755)
        cfg, text, code = self.run_setup(cards=[nv(0, *RTX4060)], nvcc=str(nvcc),
                                         nvcc_version=None)    # (the fake never answers --version)
        self.assertIsNone(cfg)
        self.assertEqual(code, 1)
        self.assert_plain_stop(text, "does not say its version", "--nvcc")

    def test_cuda_13_on_a_pascal_card_stops_with_one_plain_sentence(self):
        """The other side of the window: a Tesla P40 with only CUDA 13 - CUDA 13 dropped Pascal."""
        p40 = nv(0, "Tesla P40", 24.0, cc="61")
        cfg, text, code = self.run_setup(cards=[p40], nvcc_version=(13, 2))
        self.assertIsNone(cfg)
        self.assertEqual(code, 1)
        self.assert_plain_stop(text, "cannot build for these GPUs", "older than 13.0")

    def test_gcc_11_builds_with_the_toolkit_it_takes(self):
        cfg, text, code = self.run_setup(cards=[nv(0, *RTX4060)], gcc=11)
        self.assertIsNone(code, text[-2000:])
        self.assert_starts(cfg, text)

    def test_python_3_9_is_turned_away_by_one_plain_line(self):
        """saguaro.sh's gate: a Python that is not 3.10+ (the check its ok_py runs) is refused with the install
        commands, before any venv is made - never a traceback from saguaro.py on 3.9 syntax."""
        bindir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, bindir, ignore_errors=True)
        self.addCleanup(shutil.rmtree, bindir, True)
        for name in ("python3", "python"):
            fake = bindir / name
            fake.write_text("#!/bin/sh\nexit 1\n")           # (ok_py's check fails: not 3.10+, or no venv/ensurepip)
            fake.chmod(0o755)
        env = {**os.environ, "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}"}
        r = subprocess.run(["sh", "saguaro.sh"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
        self.assertNotIn("Traceback", r.stdout + r.stderr)
        self.assertEqual(r.returncode, 1)
        self.assertIn("Python 3.10 or newer", r.stdout)
        self.assertIn("apt-get install", r.stdout)
        self.assertFalse((ROOT / ".venv").exists())          # (nothing half-made is left behind)


if __name__ == "__main__":
    unittest.main()