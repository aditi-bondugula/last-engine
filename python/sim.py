"""Last Engine simulator in Python: land a booster after its engines fail.

It uses the same physics as ../sim.js, but flies thousands of rockets at once
with NumPy, which is what training an AI needs.
Units are metres, seconds and radians. Simplified and fictional.
"""
import numpy as np

DT = 1 / 60               # length of one time step
GRAVITY = 9.81
THRUST = 14.0             # acceleration from ONE engine at full power
OFFSETS = np.array([-1.0, 0.0, 1.0])  # engine positions: left, centre, right
OFFSET_TURN = 0.0055      # how strongly an off-centre engine twists the rocket
GIMBAL_TURN = 0.06        # how strongly swinging the nozzles turns it
MAX_GIMBAL = 0.24
FIN_TURN = 0.12           # steering fins, which work even with engines off
DAMPING = 0.05
FUEL = 42.0               # engine-seconds at full power
DIAGNOSE = 0.6            # seconds before a pilot notices a dead engine
PAD, MAX_VY, MAX_VX, MAX_TILT = 25.0, 6.0, 4.0, 0.16  # limits for a safe landing


class Rockets:
    """A batch of n rockets, all falling at the same time."""

    def __init__(self, n: int, failures: int = 1, seed: int | None = None,
                 latest: float = 10.5, wind: float = 1.0, start: float = 1.0):
        """latest is the last second an engine can die. wind and start (distance from
        the pad) multiply the normal conditions, for stress tests."""
        self.rng = np.random.default_rng(seed)
        spread = lambda width: (self.rng.random(n) - 0.5) * width
        self.n, self.t, self.wind = n, 0.0, wind
        self.x, self.y = spread(200 * start), np.full(n, 820.0)
        self.vx, self.vy = spread(16), -72 - self.rng.random(n) * 12
        self.tilt, self.spin = spread(0.16), np.zeros(n)
        self.fuel = np.full(n, FUEL)
        self.gust, self.breeze = np.zeros(n), spread(1.2 * wind)
        # Each engine gets a time when it dies. Healthy ones never do.
        order = self.rng.random((n, 3)).argsort(axis=1)
        self.dies_at = np.where(order < failures, 1.5 + self.rng.random((n, 3)) * (latest - 1.5), np.inf)
        self.flying = np.ones(n, bool)
        self.landed = np.zeros(n, bool)

    def working(self) -> np.ndarray:
        """Which engines really work right now."""
        return (self.t < self.dies_at).astype(float)

    def known_working(self) -> np.ndarray:
        """Which engines the pilot thinks work. It finds out slightly late."""
        return (self.t < self.dies_at + DIAGNOSE).astype(float)

    def step(self, throttle: np.ndarray, gimbal: np.ndarray) -> None:
        """Move every flying rocket forward. throttle is 0 to 1, gimbal is -1 to 1."""
        self.t += DT
        engines = self.working()
        alive = engines.sum(axis=1)
        throttle = np.where(self.fuel > 0, np.clip(throttle, 0, 1), 0)
        gimbal = np.clip(gimbal, -1, 1)
        push = alive * THRUST * throttle

        fuel = np.maximum(0, self.fuel - alive * throttle * DT)
        gust = self.gust + (-0.5 * self.gust + (self.rng.random(self.n) - 0.5) * 12 * self.wind) * DT
        # Losing a side engine leaves the thrust off-centre, which twists the rocket
        twist = -(engines @ OFFSETS) * THRUST * throttle * OFFSET_TURN
        steer = push * GIMBAL_TURN * np.sin(gimbal * MAX_GIMBAL) + gimbal * FIN_TURN
        spin = self.spin + (twist + steer - self.spin * DAMPING) * DT
        tilt = self.tilt + spin * DT
        vx = self.vx + (push * np.sin(tilt) + gust + self.breeze - 0.03 * self.vx) * DT
        vy = self.vy + (push * np.cos(tilt) - GRAVITY) * DT
        x, y = self.x + vx * DT, self.y + vy * DT

        # Rockets that already touched down stay where they are
        new = dict(fuel=fuel, gust=gust, spin=spin, tilt=tilt, vx=vx, vy=vy, x=x, y=y)
        for name, value in new.items():
            setattr(self, name, np.where(self.flying, value, getattr(self, name)))

        down = self.flying & (self.y <= 0)
        safe = ((np.abs(self.x) <= PAD) & (-self.vy <= MAX_VY)
                & (np.abs(self.vx) <= MAX_VX) & (np.abs(self.tilt) <= MAX_TILT))
        self.landed |= down & safe
        self.flying &= ~down


def steer(r: Rockets, want_tilt: np.ndarray, throttle: np.ndarray) -> np.ndarray:
    """Swing the nozzles and fins to reach a tilt, cancelling twist from dead engines."""
    known = r.known_working()
    trim = known @ OFFSETS * OFFSET_TURN
    turn = 3 * (want_tilt - r.tilt) - 2.8 * r.spin
    power = known.sum(axis=1) * THRUST * throttle * GIMBAL_TURN * MAX_GIMBAL + FIN_TURN
    return np.clip((turn + THRUST * throttle * trim) / power, -1, 1)


def late_pilot(r: Rockets) -> tuple[np.ndarray, np.ndarray]:
    """Falls fast, then brakes at the last safe moment. Saves fuel, hates surprises."""
    full = np.maximum(r.known_working().sum(axis=1), 1) * THRUST
    high = np.maximum(0, r.y - 3)
    brake = np.maximum(1.2, np.minimum(full * 0.85, 26) - GRAVITY)
    want = -np.sqrt(2 * brake * high) * 0.92 - 1.6
    ease = np.where(high > 0, 0.85 * brake * np.minimum(1, r.vy / want), 0)
    throttle = (GRAVITY + ease + 1.4 * (want - r.vy)) / (full * np.maximum(0.6, np.cos(r.tilt)))
    # Keep some thrust on while far from the pad, so leaning can move the rocket sideways
    off_course = (r.y > 90) & (np.abs(r.x + 3 * r.vx) > 12)
    throttle = np.clip(throttle, np.where(off_course, 0.35, 0), 1)
    limit = np.where(r.y > 60, 0.38, 0.13)
    want_tilt = np.clip((-0.09 * r.x - 0.62 * r.vx) / np.maximum(4, full * throttle), -limit, limit)
    return throttle, steer(r, want_tilt, throttle)


def careful_pilot(r: Rockets, brake: float = 3.2, lean: float = 0.13,
                  soften: float = 12) -> tuple[np.ndarray, np.ndarray]:
    """Brakes early, as if only one engine will be left. Very safe, burns more fuel.

    brake is the slowdown it plans for (higher brakes later), lean is the most it may
    tilt, and soften divides how hard it leans toward the pad.
    """
    safe_speed = -np.sqrt(2 * brake * np.maximum(0, r.y - 3)) - 1.6
    throttle = np.where(r.vy < safe_speed, 1.0, late_pilot(r)[0])
    want_tilt = np.clip((-0.09 * r.x - 0.62 * r.vx) / soften, -lean, lean)
    return throttle, steer(r, want_tilt, throttle)


def tuned_pilot(r: Rockets) -> tuple[np.ndarray, np.ndarray]:
    """The careful autopilot with the best settings found by tune.py."""
    return careful_pilot(r, brake=3.8, lean=0.38, soften=12)


def fly(pilot, n: int = 1000, failures: int = 1, seed: int | None = None) -> dict:
    """Fly n rockets to the ground and report how it went."""
    r = Rockets(n, failures, seed)
    while r.flying.any() and r.t < 120:
        r.step(*pilot(r))
    return {"landed": r.landed.mean(), "fuel_used": 1 - r.fuel.mean() / FUEL}
