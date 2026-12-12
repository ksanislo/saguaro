"""PLAN-solo-mode-flag: the QFN engine is multi-conversation from the start - every request goes to a batch slot
(BGEN) from its first token, and a slot left alone decodes at solo speed in place, so there is no solo-vs-slot split and no copy between the two homes either way.  The main
context is no longer a home at all (PLAN-solo-loop-removal step 4: an admission a slot could not hold waits for a
running request to end, tries a slot again, or fails honestly - serve/test_batch_admit_fallback.py).

Two long conversations that alternate without overlapping settle in their own slots: each one's next turn is
routed to the slot that holds its start (pick_slot's held-prefix rule), read beside the slots or resumed in
place - never through the main context.

The real QFN driver (serve/qfn_engine.py) runs against a fake engine that logs which path each request took."""
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve import qfn_engine as QE

FAKE = r'''import sys, threading, queue, time
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1])
log = open(args[args.index("--log") + 1], "a")
def note(s):
    log.write(s + "\n"); log.flush()
print(f"INFO engine=0.1.49 batch_slots={slots} slot_cache=1 batch_groups={slots} slot_admit=1 slot_keep=1", flush=True)
print("READY 1048576 stop", flush=True)
held = {}                                   # slot -> ids it holds
REPLY = [11, 12, 13, 257]
for line in sys.stdin:
    line = line.strip()
    if line == "QUIT":
        break
    if not line or line == "STOP" or line.startswith(("BSTOP", "BYIELD")):
        continue
    f = line.split()
    ids = [int(x) for x in f[-1].split(",")]
    if f[0] == "GEN":
        note(f"GEN {len(ids)}")             # (never: every request goes to a slot - PLAN-solo-mode-flag)
        for t in REPLY:
            print(f"T {t}", flush=True)
        print(f"DONE {len(REPLY)} {len(ids)} 5.0 1.0 stop 0 0 0", flush=True)
        continue
    slot = int(f[1])
    h = held.get(slot, [])
    own = 0
    while own < min(len(h), len(ids)) and h[own] == ids[own]:
        own += 1
    direct = own * 2 >= len(ids)             # the engine's admission rule: the slot's own conversation
    note(f"BGEN {slot} {len(ids)} direct={int(direct)}")
    print(f"BQ {slot} {int(direct)}", flush=True)
    if direct:
        print(f"BRA {slot} 1 prompt={len(ids)} reused={own} read_ms=5.0 wait_ms=1.0", flush=True)
        rest = REPLY
    else:
        print(f"T {REPLY[0]}", flush=True)
        print(f"DONE 1 {len(ids)} 5.0 1.0 length 0 0 0", flush=True)
        print(f"BADM {slot} 1", flush=True)
        rest = REPLY[1:]
    for t in rest:
        print(f"BT {slot} {t}", flush=True)
    print(f"BDONE {slot} {len(REPLY)} stop 1.0", flush=True)
    held[slot] = ids + REPLY[:-1]
'''

TURN = QE.StrataEngine.TURN_ID


def chat(seed: int, turns: int, n: int = 200) -> list[int]:
    """A prompt of `turns` turns, each opened by the turn token; `seed` tells conversations apart."""
    out: list[int] = []
    for t in range(turns):
        out += [TURN] + [1000 + seed * 100 + (t * 7 + k) % 90 for k in range(n)]
    return out + [TURN, 3]


class SlotSolo(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_qfn.py"
        script.write_text(FAKE, encoding="utf-8")
        self.log = Path(self.tmp.name) / "requests.log"
        real = QE.subprocess.Popen
        with mock.patch.object(QE.subprocess, "Popen",
                               lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
            self.eng = QE.StrataEngine("saguaro-qfn", ["--batch", "3", "--log", str(self.log)])

    def tearDown(self):
        self.eng.unload()
        self.tmp.cleanup()

    def run_one(self, ids):
        out = [t for t in self.eng.generate_batched(list(ids), 16, {}, threading.Event()) if t is not None]
        self.assertEqual(out, [11, 12, 13, 257])
        self.assertFalse(any(self.eng.slot_busy))
        return out

    def paths(self):
        return [ln.split()[0] + (" " + ln.split()[1] if ln.startswith("BGEN") else "")
                for ln in self.log.read_text().splitlines() if ln.startswith(("GEN", "BGEN"))]

    def test_two_alternating_chats_settle_in_their_own_places(self):
        a1, b1 = chat(1, 3), chat(2, 3)
        self.run_one(a1)                                   # A: the first free slot, read the old way (nothing held)
        a2 = a1 + [21, 22] + chat(1, 1)                    # its next turn, the reply rendered again
        self.run_one(a2)                                   # A again: routed to the slot that holds its start
        self.run_one(b1)                                   # B: its own slot (A's slot keeps A for A's next turn)
        self.run_one(a2 + [21] + chat(1, 1))               # A again
        self.run_one(b1 + [21] + chat(2, 1))               # B's next turn: in its slot, read beside
        self.run_one(a2 + [21] + chat(1, 2))               # and A stays in its slot
        # every request went to a slot (BGEN) - none through the main context (GEN)
        self.assertEqual(self.paths(), ["BGEN 0", "BGEN 0", "BGEN 1", "BGEN 0", "BGEN 1", "BGEN 0"])
        lines = [ln for ln in self.log.read_text().splitlines() if ln.startswith("BGEN")]
        # the first read of each conversation is the old way (nothing held yet); every later turn resumes in
        # place, read beside the slots (the slot holds its start)
        self.assertTrue(lines[0].endswith("direct=0") and lines[2].endswith("direct=0"), lines)
        self.assertTrue(lines[1].endswith("direct=1") and lines[3].endswith("direct=1")
                        and lines[4].endswith("direct=1") and lines[5].endswith("direct=1"), lines)

    def test_no_request_ever_takes_the_main_context(self):
        self.run_one(chat(1, 3))
        self.run_one(chat(2, 3))
        self.run_one(chat(1, 4))
        self.assertEqual([p for p in self.paths() if p == "GEN"], [])
        self.assertEqual(len(self.paths()), 3)

    def test_a_request_that_ends_early_leaves_the_engine_in_step(self):
        a = chat(1, 3)
        gen = self.eng.generate_batched(list(a), 16, {}, threading.Event())
        self.assertEqual(next(gen), 11)
        gen.close()                                                           # the consumer left: BSTOP, the slot
        self.assertFalse(self.eng.ctl.locked())                               #  is freed at its BDONE (in the
        for _ in range(100):                                                  #  background)
            if not any(self.eng.slot_busy):
                break
            time.sleep(0.05)
        self.assertFalse(any(self.eng.slot_busy))


if __name__ == "__main__":
    unittest.main()