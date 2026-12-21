import subprocess
import sys
import unittest
from pathlib import Path

from gestures import FINGERS, INDEX_TIP, MIDDLE_TIP, PINKY_TIP, RING_TIP, GestureState
from morse_engine import MorseEngine


def distances(**kwargs):
    names = {"index": INDEX_TIP, "middle": MIDDLE_TIP, "ring": RING_TIP, "pinky": PINKY_TIP}
    return dict.fromkeys(FINGERS, 0.8) | {names[k]: v for k, v in kwargs.items()}


class GestureTests(unittest.TestCase):
    def setUp(self):
        self.machine = GestureState()

    def tick(self, now, **near):
        return [e.kind for e in self.machine.update(distances(**near), now)]

    def test_held_index_only_types_once_and_hysteresis_handles_jitter(self):
        self.assertEqual(self.tick(0, index=.2), ["dot"])
        self.assertEqual(self.tick(.8, index=.33), [])
        self.assertEqual(self.tick(2, index=.2), [])
        self.assertEqual(self.tick(2.1), [])
        self.assertEqual(self.tick(2.2, index=.2), ["dot"])

    def test_ring_space_requires_two_separate_pinches(self):
        self.assertEqual(self.tick(0, ring=.2), ["confirm"])
        self.assertEqual(self.tick(.5, ring=.2), [])
        self.tick(.51)
        self.assertEqual(self.tick(.55, ring=.2), ["space"])

    def test_intervening_symbol_breaks_ring_double_tap(self):
        self.assertEqual(self.tick(0, ring=.2), ["confirm"])
        self.tick(.05)
        self.assertEqual(self.tick(.1, middle=.2), ["dash"])
        self.tick(.15)
        self.assertEqual(self.tick(.3, ring=.2), ["confirm"])

    def test_only_closest_finger_emits(self):
        self.assertEqual(self.tick(0, index=.25, middle=.19), ["dash"])

    def test_pinky_click_then_hold(self):
        self.assertEqual(self.tick(0, pinky=.2), [])
        self.assertEqual(self.tick(.2), ["backspace"])
        self.assertEqual(self.tick(1, pinky=.2), [])
        self.assertEqual(self.tick(2.1, pinky=.2), ["clear_all"])
        self.assertEqual(self.tick(3, pinky=.2), [])
        self.assertEqual(self.tick(4), [])

    def test_tracking_loss_does_not_delete_or_retrigger(self):
        self.tick(0, pinky=.2)
        self.assertEqual(self.machine.update(None, .1), [])
        self.assertEqual(self.tick(.2, pinky=.2), [])
        self.assertEqual(self.tick(.3), [])
        self.assertEqual(self.tick(.4, index=.2), ["dot"])


class MorseTests(unittest.TestCase):
    def test_demo(self):
        run = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "main.py"), "--demo"],
                             check=True, capture_output=True, text=True, timeout=5)
        self.assertEqual(run.stdout.strip(), "SOS")

    def test_edit_and_confirm(self):
        e = MorseEngine()
        e.add_dot()
        e.add_dash()
        self.assertEqual(e.get_prediction(), "A")
        self.assertEqual(e.confirm(), "A")
        e.add_space()
        e.add_dash()
        e.backspace()
        self.assertEqual(e.message, "A ")
        self.assertEqual(e.current_morse, "")
        e.clear_all()
        self.assertEqual(e.message, "")

    def test_buffer_has_maximum_morse_symbol_length(self):
        e = MorseEngine()
        for _ in range(20):
            e.add_dot()
        self.assertEqual(e.confirm(), "5")


if __name__ == "__main__":
    unittest.main()
