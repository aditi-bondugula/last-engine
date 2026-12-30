"""What did reinforcement learning add? Run with: python ablation.py

Compares each AI right after stage 1 (imitation) with the same AI after stage 2 (PPO),
for 5 training seeds. seeds/0.pt to seeds/4.pt come from:
    python train.py --seed 0 --out seeds/0.pt   (and so on)
"""
import numpy as np
import torch

from sim import FUEL, tuned_pilot
from stress import LATE, fly, load
from train import Pilot, imitate

N, EXAM = 10_000, 777_000  # flights per test, and a seed used nowhere else


def exam(pilot) -> list[float]:
    """Landing rate and fuel with two engines lost, then landing rate in 3x wind."""
    r = fly(pilot, N, EXAM, latest=LATE)
    windy = fly(pilot, N, EXAM, latest=LATE, wind=3)
    return [r.landed.mean() * 100, (1 - r.fuel.mean() / FUEL) * 100, windy.landed.mean() * 100]


def main() -> None:
    copied, trained = [], []
    print(f"Two engines lost, {N:,} flights per test")
    print("seed  stage        landed   fuel   landed in 3x wind")
    for seed in range(5):
        torch.manual_seed(seed)  # same start as train.py, so this repeats its stage 1
        pilot = Pilot()
        imitate(pilot, np.random.default_rng(seed))
        for name, rows, who in [("imitation", copied, pilot), ("plus RL", trained, load(f"seeds/{seed}.pt"))]:
            rows.append(exam(who))
            print(f"{seed:<6}{name:<12}{rows[-1][0]:6.2f}%{rows[-1][1]:6.1f}%{rows[-1][2]:8.1f}%", flush=True)
    for name, rows in [("imitation", copied), ("plus RL", trained)]:
        print(f"\n{name}: average (lowest to highest)")
        for label, column in zip(["landed", "fuel", "landed in 3x wind"], np.array(rows).T):
            print(f"  {label:<18}{column.mean():6.2f}% ({column.min():.2f} to {column.max():.2f}%)")
    landed, fuel, windy = exam(tuned_pilot)
    print(f"\ntuned rules, same test: landed {landed:.2f}%, fuel {fuel:.1f}%, 3x wind {windy:.1f}%")


if __name__ == "__main__":
    main()
