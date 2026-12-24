"""Copy the trained AI pilot into the browser game. Run with: python export.py

Reads pilot.pt and writes ../pilot.js, so the game needs no Python or PyTorch.
"""
import json

import torch

weights = torch.load("pilot.pt", weights_only=True)
layers = [{"w": [[float(f"{v:.6g}") for v in row] for row in weights[f"actor.{i}.weight"].tolist()],
           "b": [float(f"{v:.6g}") for v in weights[f"actor.{i}.bias"].tolist()]} for i in (0, 2, 4)]

CODE = """// The trained AI pilot, made by python/export.py. Don't edit by hand: retrain and export again.
(function (root) {
  const Sim = typeof module !== 'undefined' ? require('./sim.js') : root.Sim, C = Sim.C;
  const HOLD = 6, TILT_LIMIT = 0.38;  // same settings as python/train.py
  const LAYERS = __LAYERS__;
  const NET = LAYERS.map(l => ({ w: Float64Array.from(l.w.flat()), b: l.b, inputs: l.w[0].length }));

  // What the AI can see. It never sees future failures.
  function observe(s) {
    const h = Math.max(s.y, 0);
    return [s.x / 100, h / 800, Math.sqrt(h / 800), s.vx / 15, s.vy / 80, s.tilt * 4, s.spin * 4,
      s.fuel / C.fuel, s.known[0], s.known[1], s.known[2], (s.vy + Math.sqrt(2 * 3.2 * h)) / 40];
  }
  // Run the neural network: 12 inputs, two layers of 64, 2 outputs (throttle and lean)
  function think(input) {
    NET.forEach((layer, n) => {
      const out = new Array(layer.b.length);
      for (let i = 0, k = 0; i < out.length; i++) {
        let sum = layer.b[i];
        for (let j = 0; j < layer.inputs; j++) sum += layer.w[k++] * input[j];
        out[i] = n < 2 ? Math.tanh(sum) : sum;
      }
      input = out;
    });
    return input;
  }
  function aiPilot(s) {
    const m = s.ai || (s.ai = { steps: 0 });
    if (m.steps++ % HOLD === 0) m.action = think(observe(s));  // decides 10 times a second
    const throttle = Math.max(0, Math.min(1, (m.action[0] + 1) / 2));
    const lean = Math.max(-1, Math.min(1, m.action[1])) * TILT_LIMIT;
    return { throttle, gimbal: Sim.steer(s, lean, throttle) };
  }
  const api = { observe, think, aiPilot };
  if (typeof module !== 'undefined') module.exports = api; else root.AI = api;
})(typeof window !== 'undefined' ? window : globalThis);
"""

with open("../pilot.js", "w") as f:
    f.write(CODE.replace("__LAYERS__", json.dumps(layers, separators=(",", ":"))))
print("Wrote ../pilot.js")
