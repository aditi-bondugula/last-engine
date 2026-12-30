"""Train an AI pilot to land after engine failures. Run with: python train.py

Stage 1, imitation: the network copies the careful autopilot, so it starts out safe.
Stage 2, reinforcement learning (PPO): it practises on its own and is rewarded
for landing and for saving fuel.
"""
import argparse
import time

import numpy as np
import torch
from torch import nn

from sim import FUEL, MAX_TILT, MAX_VX, MAX_VY, PAD, Rockets, careful_pilot, late_pilot, steer, tuned_pilot

HOLD = 6           # keep each decision for 6 steps, so the AI decides 10 times a second
TILT_LIMIT = 0.38  # most the AI may ask the rocket to lean
LATEST = 22.0      # in training, engines can die at any point in the flight (seconds)


def observe(r: Rockets) -> torch.Tensor:
    """What the AI can see, scaled to roughly -1 to 1. It never sees future failures."""
    height = np.maximum(r.y, 0)
    known = r.known_working()
    cols = [r.x / 100, height / 800, np.sqrt(height / 800), r.vx / 15, r.vy / 80,
            r.tilt * 4, r.spin * 4, r.fuel / FUEL, known[:, 0], known[:, 1], known[:, 2],
            (r.vy + np.sqrt(2 * 3.2 * height)) / 40]  # speed compared with a safe speed
    return torch.as_tensor(np.stack(cols, axis=1), dtype=torch.float32)


class Pilot(nn.Module):
    """Two small networks: one picks actions, one predicts how well the flight will go."""

    def __init__(self, size: int = 64):
        super().__init__()
        net = lambda out: nn.Sequential(nn.Linear(12, size), nn.Tanh(),
                                        nn.Linear(size, size), nn.Tanh(), nn.Linear(size, out))
        self.actor, self.critic = net(2), net(1)
        self.log_std = nn.Parameter(torch.full((2,), -1.5))  # how much it experiments

    def actions(self, obs: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.actor(obs), self.log_std.exp())

    def __call__(self, r: Rockets) -> tuple[np.ndarray, np.ndarray]:
        """Fly like the pilots in sim.py: returns throttle and gimbal, with no experimenting."""
        if round(r.t * 60) % HOLD == 0:
            with torch.no_grad():
                self.held = self.actor(observe(r)).numpy()
        return controls(r, self.held)


def controls(r: Rockets, action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Turn the network's two outputs into throttle and gimbal."""
    throttle = np.clip((action[:, 0] + 1) / 2, 0, 1)
    want_tilt = np.clip(action[:, 1], -1, 1) * TILT_LIMIT
    return throttle, steer(r, want_tilt, throttle)


def final_reward(r: Rockets) -> np.ndarray:
    """+10 for landing, -10 or worse for crashing."""
    too_much = (np.maximum(0, np.abs(r.x) / PAD - 1) + np.maximum(0, -r.vy / MAX_VY - 1)
                + np.maximum(0, np.abs(r.vx) / MAX_VX - 1) + np.maximum(0, np.abs(r.tilt) / MAX_TILT - 1))
    return np.where(r.landed, 10, -10 - 2 * np.minimum(too_much, 5))


def mixed_batch(n: int, rng: np.random.Generator) -> Rockets:
    """Rockets that will lose 0, 1 or 2 engines. The AI isn't told which."""
    return Rockets(n, rng.integers(0, 3, (n, 1)), seed=int(rng.integers(1 << 31)), latest=LATEST)


def imitate(pilot: Pilot, rng: np.random.Generator, rounds: int = 12) -> None:
    """Stage 1: copy the careful autopilot."""
    opt = torch.optim.Adam(pilot.actor.parameters(), lr=1e-3)
    seen, answers = [], []
    for i in range(rounds):
        r = mixed_batch(500, rng)
        while r.flying.any() and r.t < 60:
            if round(r.t * 60) % HOLD == 0:
                obs, throttle = observe(r), careful_pilot(r)[0]
                want_tilt = np.clip((-0.09 * r.x - 0.62 * r.vx) / 12, -0.13, 0.13)
                teacher = np.stack([throttle * 2 - 1, want_tilt / TILT_LIMIT], axis=1)
                seen.append(obs[r.flying])
                answers.append(torch.as_tensor(teacher[r.flying], dtype=torch.float32))
                # The student flies after round one, so it also learns to fix its own mistakes
                action = teacher if i == 0 else pilot.actor(obs).detach().numpy()
            r.step(*controls(r, action))
        x, y = torch.cat(seen), torch.cat(answers)
        for _ in range(400):
            pick = torch.randint(len(x), (1024,))
            loss = (pilot.actor(x[pick]) - y[pick]).pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step()


def practise(pilot: Pilot, rng: np.random.Generator, n: int, fuel_price: float) -> dict:
    """Fly n rockets with some experimenting and record everything that happened."""
    r, log = mixed_batch(n, rng), {k: [] for k in ("obs", "action", "logp", "value", "reward", "alive")}
    while r.flying.any() and r.t < 60:
        obs, alive, fuel = observe(r), r.flying.copy(), r.fuel.copy()
        with torch.no_grad():
            dist = pilot.actions(obs)
            action = dist.sample()
            logp, value = dist.log_prob(action).sum(1), pilot.critic(obs)[:, 0]
        for _ in range(HOLD):
            r.step(*controls(r, action.numpy()))
        reward = -fuel_price * (fuel - r.fuel) / FUEL
        reward += np.where(alive & ~r.flying, final_reward(r), 0)
        for k, v in dict(obs=obs, action=action, logp=logp, value=value,
                         reward=torch.as_tensor(reward, dtype=torch.float32),
                         alive=torch.as_tensor(alive)).items():
            log[k].append(v)
    return {k: torch.stack(v) for k, v in log.items()}


def improve(pilot: Pilot, opt: torch.optim.Optimizer, log: dict, gamma=0.999, lam=0.95) -> None:
    """One PPO update: do more of what went better than expected, in small careful steps."""
    alive, value = log["alive"], log["value"] * log["alive"]
    advantage, running = torch.zeros_like(value), torch.zeros(value.shape[1])
    for t in reversed(range(len(value))):
        following = value[t + 1] if t + 1 < len(value) else torch.zeros_like(running)
        surprise = log["reward"][t] + gamma * following - value[t]
        running = (surprise + gamma * lam * running) * alive[t]
        advantage[t] = running
    target = (advantage + value)[alive]
    advantage = advantage[alive]
    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
    obs, action, old_logp = log["obs"][alive], log["action"][alive], log["logp"][alive]
    for _ in range(4):
        for pick in torch.randperm(len(obs)).split(8192):
            dist = pilot.actions(obs[pick])
            ratio = (dist.log_prob(action[pick]).sum(1) - old_logp[pick]).exp()
            gain = torch.min(ratio * advantage[pick], ratio.clamp(0.8, 1.2) * advantage[pick]).mean()
            miss = (pilot.critic(obs[pick])[:, 0] - target[pick]).pow(2).mean()
            opt.zero_grad(); (-gain + 0.05 * miss).backward()
            nn.utils.clip_grad_norm_(pilot.parameters(), 0.5); opt.step()


def score(pilot, n: int, seed: int, latest: float = LATEST) -> list[dict]:
    """Landing rate and fuel use for 0, 1 and 2 lost engines."""
    rows = []
    for failures in range(3):
        r = Rockets(n, failures, seed + failures, latest)
        while r.flying.any() and r.t < 120:
            r.step(*pilot(r))
        rows.append({"landed": r.landed.mean(), "fuel": 1 - r.fuel.mean() / FUEL})
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rounds", type=int, default=160)
    p.add_argument("--rockets", type=int, default=1024)
    p.add_argument("--fuel-price", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="pilot.pt")
    a = p.parse_args()
    torch.manual_seed(a.seed)
    rng, pilot, start = np.random.default_rng(a.seed), Pilot(), time.time()

    def show(label, rows):
        cells = "  ".join(f"{x['landed']:6.1%} /{x['fuel']:4.0%}" for x in rows)
        print(f"{label:<16}{cells}   {time.time() - start:5.0f}s", flush=True)

    print("landed / fuel   0 lost        1 lost        2 lost")
    imitate(pilot, rng)
    show("after copying", score(pilot, 1000, 10_000))

    opt, best = torch.optim.Adam(pilot.parameters(), lr=3e-4), -np.inf
    for i in range(1, a.rounds + 1):
        opt.param_groups[0]["lr"] = 3e-4 * (1 - 0.9 * i / a.rounds)
        improve(pilot, opt, practise(pilot, rng, a.rockets, a.fuel_price))
        if i % 20 == 0:
            rows = score(pilot, 1000, 10_000)
            show(f"round {i}", rows)
            # Keep the best version: the same trade-off between landing and fuel as in training
            total = np.mean([20 * x["landed"] - a.fuel_price * x["fuel"] for x in rows])
            if total > best:
                best = total
                torch.save(pilot.state_dict(), a.out)

    # The final exam uses new flights that played no part in choosing the best version
    pilot.load_state_dict(torch.load(a.out))
    for title, latest in [("engines die early", 10.5), ("engines die at any point", LATEST)]:
        print(f"\nFinal exam, {title}, 10,000 new flights per column")
        for name, who in [("brakes late", late_pilot), ("brakes early", careful_pilot),
                          ("tuned rules", tuned_pilot), ("AI pilot", pilot)]:
            show(name, score(who, 10_000, 999_000, latest))


if __name__ == "__main__":
    main()
