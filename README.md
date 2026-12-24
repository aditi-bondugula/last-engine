# Last Engine

An AI pilot that lands a rocket after its engines fail, trained with reinforcement learning.

![Screenshot](screenshot.png)

**Play the game:** https://aditi-bondugula.github.io/last-engine/

## Results

Landing rate / fuel used, on 10,000 new simulated flights per column:

| Pilot | 0 engines lost | 1 lost | 2 lost |
|---|---|---|---|
| Brakes late (rules) | 99.9% / 38% | 96.2% / 37% | 7.4% / 28% |
| Brakes early (rules) | 99.0% / 56% | 99.4% / 52% | 99.7% / 55% |
| **AI pilot** | **100.0% / 47%** | **100.0% / 49%** | **100.0% / 48%** |

Percentages are rounded. The AI lands more often than both rule-based pilots and uses less fuel than the safe one.

## How it works

1. **Simulator:** 2D rocket physics in NumPy that flies thousands of rockets at once
2. **Imitation:** the AI first copies the safe pilot
3. **Reinforcement learning (PPO):** it then practices on its own, rewarded for landing and saving fuel
4. **Final exam:** it is tested on new flights that were not used in training

The AI is never told which engines will fail. The trained pilot is saved in `python/pilot.pt`.

## Run it

```
cd python
pip install numpy pytest torch
pytest
python train.py
```

Training takes about 15 minutes on Google Colab.

## Limits

- Simplified 2D physics with made-up numbers, not a model of any real rocket
- The AI only trained on engine failures early in the flight. With later failures, its landing rate with 2 engines lost dropped to about 86%
- The browser game uses the rule-based pilots, not the AI

## Next steps

- [ ] Train on later engine failures
- [ ] Add the AI pilot to the browser game
