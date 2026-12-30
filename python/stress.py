"""Monte Carlo stress test: find out where each pilot fails. Run with: python stress.py

For every scenario it reports
- the landing rate with a 95% confidence interval, because a test is only an estimate
- tail risk: the average touchdown speed of the worst 5% of flights
  (called expected shortfall in finance). A safe landing is under 6 m/s.
  It covers speed only: a gentle touchdown that misses the pad still counts as a crash.
It also draws stress.png: landing rate against when the second engine dies.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from sim import Rockets, careful_pilot, late_pilot, tuned_pilot
from train import Pilot

LATE = 22.0  # engines can die at any point in the flight
SCENARIOS = {
    "Normal": {},
    "Late engine failures": {"latest": LATE},
    "3x wind": {"wind": 3},
    "Starts 50% further away": {"start": 1.5},
    "All of them at once": {"latest": LATE, "wind": 3, "start": 1.5},
}


def confidence_interval(landed: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval. Unlike the simple formula, it still works near 0% and 100%."""
    p = landed / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    margin = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - margin), min(1.0, centre + margin)


def tail_risk(speeds: np.ndarray, worst: float = 0.05) -> float:
    """Average of the worst 5% of touchdown speeds."""
    count = max(1, int(len(speeds) * worst))
    return float(np.sort(speeds)[-count:].mean())


def fly(pilot, n: int, seed: int, failures: int = 2, **conditions) -> Rockets:
    r = Rockets(n, failures, seed, **conditions)
    while r.flying.any() and r.t < 120:
        r.step(*pilot(r))
    return r


def draw(pilots: dict, n: int, seed: int, path: str = "../stress.png") -> None:
    """Landing rate, with its confidence interval, by when the second engine died."""
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    edges = np.arange(3, LATE + 1)
    for (name, pilot), color in zip(pilots.items(), ["#a9b1bd", "#1d4e6b", "#4f9d69", "#f0a35e", "#d92f1c"]):
        r = fly(pilot, n, seed, latest=LATE)
        second = np.sort(r.dies_at, axis=1)[:, 1]
        groups = [r.landed[(second >= a) & (second < a + 1)] for a in edges[:-1]]
        rate = np.array([g.mean() for g in groups]) * 100
        low, high = np.array([confidence_interval(g.sum(), len(g)) for g in groups]).T * 100
        ax.plot(edges[:-1] + 0.5, rate, color=color, lw=2.5, label=name)
        ax.fill_between(edges[:-1] + 0.5, low, high, color=color, alpha=0.2, lw=0)
    ax.set(xlabel="When the second engine died (seconds into the flight)", ylabel="Landed (%)",
           ylim=(-2, 103), title="Landing rate with two engines lost (shaded: 95% confidence)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5)
    fig.savefig(path, bbox_inches="tight")


def load(path: str) -> Pilot:
    ai = Pilot()
    ai.load_state_dict(torch.load(path, weights_only=True))
    return ai


def main(n: int = 10_000, seed: int = 555_000) -> None:
    # pilot_v1.pt only practised with engines dying early. pilot.pt is the current AI.
    pilots = {"Brakes late": late_pilot, "Brakes early": careful_pilot, "Tuned rules": tuned_pilot,
              "AI, before": load("pilot_v1.pt"), "AI, after": load("pilot.pt")}
    print(f"Two engines lost, {n:,} flights per row\n")
    print(f"| {'Scenario':<24} | {'Pilot':<12} | Landed | 95% confidence | Worst 5% speed |")
    print("|---|---|---|---|---|")
    for scenario, conditions in SCENARIOS.items():
        for name, pilot in pilots.items():
            r = fly(pilot, n, seed, **conditions)
            low, high = confidence_interval(r.landed.sum(), n)
            print(f"| {scenario:<24} | {name:<12} | {r.landed.mean():7.2%} | {low:7.2%} to {high:7.2%}"
                  f" | {tail_risk(-r.vy):4.1f} m/s |", flush=True)
    draw(pilots, 2 * n, seed + 1)
    print("\nSaved the chart to ../stress.png")


if __name__ == "__main__":
    main()
