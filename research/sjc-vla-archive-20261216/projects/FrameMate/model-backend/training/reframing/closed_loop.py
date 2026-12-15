"""Move a simulated camera one step at a time in response to real v1 guidance."""

from math import hypot

from training.reframing.dataset import ASPECTS, encode_view, window_geometry

# Positions are in the upright, unmirrored upload coordinates. Positive y is down.
VECTORS = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}
STARTS = ("center", "left", "right", "up", "down")
STEP_FRACTION = .08
TOLERANCE = .04
MAX_OBSERVATIONS = 6


def aspect_for(index):
    """Choose one aspect per source's zero-based position in the frozen manifest."""
    return ASPECTS[index % len(ASPECTS)]


class CameraRun:
    def __init__(self, photo, aspect, start, policy):
        if policy not in ("follow", "stay") or start not in STARTS:
            raise ValueError(f"Invalid start/policy: {start}/{policy}")
        self.photo = photo
        self.aspect = aspect
        self.policy = policy
        dx, dy = (0, 0) if start == "center" else VECTORS[start]
        self.position = (2 * dx, 2 * dy)
        self.reference, self.view = self._windows(self.position)
        self.events = []
        self.stop_reason = None

    @property
    def done(self):
        return self.stop_reason is not None

    def _windows(self, position):
        dx, dy = position
        return window_geometry(self.photo.size, self.aspect, dx * STEP_FRACTION, dy * STEP_FRACTION, 1.)

    def _offset(self, view):
        left, top, right, bottom = self.reference
        # Both windows have exactly the reference dimensions. Derive the center
        # offset from actual pixel boundaries after sensor-window rounding.
        return [(view[0] - left) / (right - left), (view[1] - top) / (bottom - top)]

    def jpeg(self):
        return encode_view(self.photo, self.view, self.aspect)

    def observe(self, response):
        """Record one business response and apply its move before rendering the next frame."""
        if self.done:
            raise RuntimeError("Episode already ended")
        status = response["status"]
        if status == "ok" and response["direction"] in (*VECTORS, "hold"):
            signal = response["direction"]
        elif status == "no_guidance":
            signal = "no_guidance"
        else:
            raise ValueError(f"Invalid framing response: {response}")

        step = len(self.events)
        previous_signal = self.events[-1]["signal"] if self.events else None
        if signal == "hold" and previous_signal == "hold":
            self.stop_reason = "two_holds"
        elif signal == "no_guidance" and previous_signal == "no_guidance":
            self.stop_reason = "two_no_guidance"
        elif step + 1 == MAX_OBSERVATIONS:
            self.stop_reason = "budget"

        position, view = self.position, self.view
        action = "none"
        blocked = False
        if not self.done and self.policy == "follow" and signal in VECTORS:
            dx, dy = VECTORS[signal]
            next_position = (position[0] + dx, position[1] + dy)
            _, next_view = self._windows(next_position)
            left, top, right, bottom = next_view
            width, height = self.photo.size
            if left < 0 or top < 0 or right > width or bottom > height:
                blocked = True
            else:
                self.position, self.view = next_position, next_view
                action = signal

        offset = self._offset(view)
        next_offset = self._offset(self.view)
        event = {
            "step": step, "position": list(position), "offset": offset,
            "distance": hypot(*offset), "aligned": max(map(abs, offset)) <= TOLERANCE,
            "reference_px": list(self.reference), "view_px": list(view),
            "signal": signal, "action": action, "boundary_blocked": blocked,
            "next_position": list(self.position), "next_offset": next_offset,
            "next_distance": hypot(*next_offset), "next_aligned": max(map(abs, next_offset)) <= TOLERANCE,
        }
        self.events.append(event)
        return event
