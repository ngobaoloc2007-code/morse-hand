"""Pure gesture state machine; distances are ratios to palm size."""
from dataclasses import dataclass

THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP = 4, 8, 12, 16, 20
FINGERS = (INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)


@dataclass(frozen=True)
class GestureEvent:
    kind: str
    finger: int


class GestureState:
    """One event per pinch, with release hysteresis and an exclusive finger."""

    def __init__(self, threshold=0.30, hold_seconds=1.0, double_tap_seconds=0.60):
        if not 0.0 < threshold < 1.0:
            raise ValueError("Pinch threshold must be between 0 and 1.")
        self.threshold = threshold
        self.release_threshold = threshold * 1.3
        self.hold_seconds = hold_seconds
        self.double_tap_seconds = double_tap_seconds
        self.active = None
        self.pressed_at = 0.0
        self.did_clear = False
        self.previous_ring = None
        self.require_release = False

    def update(self, distances, now):
        """Accept four normalized fingertip distances, or None on tracking loss."""
        if distances is None:
            self.require_release = self.require_release or self.active is not None
            self.active = None
            self.previous_ring = None
            self.did_clear = False
            return []

        closest = min(FINGERS, key=distances.__getitem__)
        if self.require_release:
            if distances[closest] >= self.release_threshold:
                self.require_release = False
            return []

        if self.active is not None:
            finger = self.active
            released = distances[finger] >= self.release_threshold
            events = []
            if finger == PINKY_TIP and not self.did_clear:
                if now - self.pressed_at >= self.hold_seconds:
                    self.did_clear = True
                    events.append(GestureEvent("clear_all", finger))
                elif released:
                    events.append(GestureEvent("backspace", finger))
            if released:
                self.active = None
            return events

        if distances[closest] >= self.threshold:
            return []
        self.active = closest
        self.pressed_at = now
        self.did_clear = False
        if closest == RING_TIP:
            if self.previous_ring is not None and now - self.previous_ring <= self.double_tap_seconds:
                self.previous_ring = None
                return [GestureEvent("space", closest)]
            self.previous_ring = now
            return [GestureEvent("confirm", closest)]

        self.previous_ring = None
        kind = {INDEX_TIP: "dot", MIDDLE_TIP: "dash"}.get(closest)
        return [GestureEvent(kind, closest)] if kind else []
