# Last Engine

Land a rocket after its engines fail. Fly it yourself, watch an autopilot, or test 1,000 landings.

![Screenshot](screenshot.png)

**Play it:** https://aditi-bondugula.github.io/last-engine/

## How it works

- `sim.js`: rocket physics, engine failures and two autopilots
- `index.html`: the game screen
- `tests/`: checks on the physics and autopilots
- `bench.js`: Monte Carlo test of both autopilots

Losing a side engine twists the rocket, so the autopilot swings the remaining nozzles to cancel it out.

## Results so far

```
late braking, 0 engines lost: 99.8% landed, 38% of fuel used
late braking, 1 engines lost: 96.6% landed, 37% of fuel used
late braking, 2 engines lost: 7.8% landed, 28% of fuel used
careful, 0 engines lost: 98.9% landed, 56% of fuel used
careful, 1 engines lost: 99.4% landed, 52% of fuel used
careful, 2 engines lost: 99.4% landed, 55% of fuel used
```

Braking late saves fuel but can't recover from losing two engines. Braking early almost always lands but costs more fuel.

**The goal for a learned pilot:** match the careful pilot's landing rate with less fuel.

## Run it

Open `index.html` in a browser. For tests and the benchmark, install Node.js, then:

```
node --test
node bench.js 2000
```

## Next steps

- [ ] Train a pilot with reinforcement learning and compare it to both autopilots
- [ ] Add sensor noise and stronger wind

## Limits

Simplified 2D physics with made-up numbers, not a model of any real rocket. No machine learning yet.
