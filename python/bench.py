"""Compare the autopilots over many landings. Run with: python bench.py"""
from sim import careful_pilot, fly, late_pilot, tuned_pilot

N = 10_000
print(f"{N:,} landings per row")
print(f"{'pilot':<14}{'engines lost':>13}{'landed':>9}{'fuel used':>11}")
for name, pilot in [("brakes late", late_pilot), ("brakes early", careful_pilot), ("tuned rules", tuned_pilot)]:
    for failures in range(3):
        result = fly(pilot, N, failures, seed=failures)
        print(f"{name:<14}{failures:>13}{result['landed']:>9.1%}{result['fuel_used']:>11.0%}")
