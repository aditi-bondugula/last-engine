# Last Engine

An AI pilot that lands a rocket after its engines fail, trained with reinforcement learning.

![Screenshot](screenshot.png)

**Watch the AI land it, or fly it yourself:** https://aditi-bondugula.github.io/last-engine/

## Results

Landing rate / fuel used, with engines dying at any point in the flight, on 10,000 new simulated flights per column:

| Pilot | 0 engines lost | 1 lost | 2 lost |
|---|---|---|---|
| Brakes late (rules) | 99.9% / 38% | 87.5% / 37% | 52.2% / 34% |
| Brakes early (rules) | 99.0% / 56% | 99.4% / 54% | 99.6% / 54% |
| **AI pilot** | **100.0% / 49%** | **100.0% / 49%** | **99.9% / 48%** |

Percentages are rounded. The AI lands at least as often as the safe pilot and uses about 10% less fuel.

## Finding and fixing a weakness

The first AI landed over 99.9% of its test flights, but it had only practiced with engines dying early. A Monte Carlo stress test showed that it crashed when the second engine died about 14 to 20 seconds in, just before landing. Retraining with failures at any point fixed it.

![Landing rate by when the second engine died, before and after](stress.png)

Two engines lost, 10,000 flights per row:

| Scenario | Brakes late (rules) | Brakes early (rules) | AI before | AI after | 95% confidence (AI after) | AI worst 5% speed, before to after |
|---|---|---|---|---|---|---|
| Normal | 6.9% | 99.7% | 100.0% | 100.0% | 99.96 to 100% | 4.7 to 4.1 m/s |
| **Late engine failures** | 53.5% | 99.6% | **63.2%** | **100.0%** | 99.94 to 100% | 9.2 to 5.5 m/s |
| **3x wind** | 5.2% | **44.1%** | 76.5% | **77.1%** | 76.3 to 78.0% | 5.2 to 5.6 m/s |
| Starts 50% further away | 10.0% | 98.5% | 100.0% | 99.96% | 99.90 to 99.98% | 4.7 to 4.2 m/s |
| All of them at once | 39.2% | 41.3% | 52.1% | 76.5% | 75.7 to 77.3% | 9.0 to 6.4 m/s |

In normal conditions the AI only matches the pilot that brakes early. Strong wind separates them: with 3x wind it lands 77% of flights, against 44% for the best rule-based pilot.

"Worst 5% speed" is the average touchdown speed of the hardest 5% of landings, known in finance as expected shortfall. A safe landing is under 6 m/s.

## How it works

1. **Simulator:** 2D rocket physics in NumPy that flies thousands of rockets at once
2. **Imitation:** the AI first copies the safe pilot
3. **Reinforcement learning (PPO):** it then practices on its own, rewarded for landing and saving fuel
4. **Final exam:** it is tested on new flights that were not used in training
5. **Browser game:** `python/export.py` copies the trained network into `pilot.js`, so it runs on any phone with no server

The network sees 12 inputs, such as height, speed, tilt, fuel, which engines still work, and how its speed compares with a safe speed. It is never told which engines will fail. The trained pilot is `python/pilot.pt`, and the first version is `python/pilot_v1.pt`.

## Run it

```
cd python
pip install -r requirements.txt
pytest
python train.py
python stress.py
```

Training takes about 20 minutes on Google Colab, and the stress test a few more. To put a newly trained pilot in the game, run `python export.py`.

For the browser version, install Node.js, then run `node --test` and `node bench.js 2000`.

## Limits

- Simplified 2D physics with made-up numbers, not a model of any real rocket
- Strong wind is still a weakness: with 3x wind and two engines lost, the AI lands about 77% of flights

## Next steps

- [x] Train on later engine failures
- [ ] Train in stronger wind
- [ ] Add sensor noise
