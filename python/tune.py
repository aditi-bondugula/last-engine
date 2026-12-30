"""Tune the careful autopilot, so the AI has a strong opponent. Run with: python tune.py

It gets the same goal as the AI: land, and save fuel. It is tuned in normal wind AND in
3x wind, which the AI never trained in, so the comparison leans in the rules' favour.
Its seeds are used nowhere else, so the final exam and stress test stay unseen.
"""
from functools import partial
from itertools import product

import numpy as np

from sim import FUEL, careful_pilot
from stress import LATE, fly

FUEL_PRICE = 10.0  # same as train.py
BRAKES = [3.2, 3.4, 3.6, 3.8, 4.0]
LEANS = [0.13, 0.25, 0.38]  # 0.38 is the most the AI may lean
SOFTENS = [8, 10, 12, 15, 20]


def total(settings: dict, n: int, seed: int) -> float:
    """Average score over 0 to 2 lost engines, in normal and 3x wind.

    It is the same trade-off between landing and fuel that picks the best AI in train.py.
    """
    points = []
    for failures, wind in product(range(3), (1, 3)):
        r = fly(partial(careful_pilot, **settings), n, seed + failures, failures, latest=LATE, wind=wind)
        points.append(20 * r.landed.mean() - FUEL_PRICE * (1 - r.fuel.mean() / FUEL))
    return float(np.mean(points))


def main() -> None:
    grid = [dict(brake=b, lean=l, soften=s) for b, l, s in product(BRAKES, LEANS, SOFTENS)]
    grid.sort(key=lambda s: total(s, 500, 20_000), reverse=True)
    # Many settings are close, so the top 8 fly again on more, new flights
    finals = sorted(((total(s, 4000, 30_000), s) for s in grid[:8]), key=lambda x: x[0], reverse=True)
    for points, settings in finals:
        print(f"{points:.3f}  {settings}")
    print("\nBefore tuning:", f"{total(dict(brake=3.2, lean=0.13, soften=12), 4000, 30_000):.3f}")


if __name__ == "__main__":
    main()
