// Last Engine simulation: a booster landing in 2D. No drawing code here, so it can be tested alone.
// Units: metres, seconds, radians. Simplified and fictional.
(function (root) {
  const C = {
    g: 9.81, thrust: 14,        // acceleration from ONE engine at full power (m/s^2)
    offsets: [-1, 0, 1],        // engine positions: left, centre, right
    offsetTurn: 0.0055, gimbalTurn: 0.06, maxGimbal: 0.24, damping: 0.05,
    finTurn: 0.12,              // steering fins, which work even with engines off
    fuel: 42,                   // engine-seconds at full power
    diagnose: 0.6,              // seconds before the autopilot notices a dead engine
    pad: 25, maxVy: 6, maxVx: 4, maxTilt: 0.16
  };
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

  function create(opts = {}, rand = Math.random) {
    const failures = opts.failures ?? 1, order = [0, 1, 2].map(i => [rand(), i]).sort((a, b) => a[0] - b[0]).map(p => p[1]);
    return {
      t: 0, x: (rand() - 0.5) * 200, y: 820, vx: (rand() - 0.5) * 16, vy: -72 - rand() * 12,
      tilt: (rand() - 0.5) * 0.16, spin: 0, fuel: C.fuel, throttle: 0, gimbal: 0,
      engines: [1, 1, 1], known: [1, 1, 1],
      plan: order.slice(0, failures).map(i => ({ engine: i, at: 1.5 + rand() * 20.5 })),
      gust: 0, breeze: (rand() - 0.5) * 1.2, state: 'fly', rand
    };
  }

  // input: { throttle 0..1, gimbal -1..1 }
  function step(s, dt, input) {
    if (s.state !== 'fly') return s;
    s.t += dt;
    for (const f of s.plan) {
      if (s.t >= f.at) s.engines[f.engine] = 0;
      if (s.t >= f.at + C.diagnose) s.known[f.engine] = 0;
    }
    s.throttle = s.fuel > 0 ? clamp(input.throttle, 0, 1) : 0;
    s.gimbal = clamp(input.gimbal, -1, 1) * C.maxGimbal;
    const alive = s.engines[0] + s.engines[1] + s.engines[2];
    const push = alive * C.thrust * s.throttle;
    s.fuel = Math.max(0, s.fuel - alive * s.throttle * dt);
    // Losing a side engine makes the remaining thrust off-centre, which twists the rocket
    let twist = 0;
    s.engines.forEach((e, i) => { twist -= e * C.thrust * s.throttle * C.offsets[i] * C.offsetTurn; });
    s.gust += (-s.gust * 0.5 + (s.rand() - 0.5) * 12) * dt;
    s.spin += (twist + push * C.gimbalTurn * Math.sin(s.gimbal) + s.gimbal / C.maxGimbal * C.finTurn - s.spin * C.damping) * dt;
    s.tilt += s.spin * dt;
    s.vx += (push * Math.sin(s.tilt) + (s.gust + s.breeze - s.vx * 0.03)) * dt;
    s.vy += (push * Math.cos(s.tilt) - C.g) * dt;
    s.x += s.vx * dt; s.y += s.vy * dt;
    if (s.y <= 0) {
      s.y = 0; s.hit = { x: s.x, vx: s.vx, vy: s.vy, tilt: s.tilt };
      const why = Math.abs(s.x) > C.pad ? 'Missed the pad' : -s.vy > C.maxVy ? 'Too fast'
        : Math.abs(s.vx) > C.maxVx ? 'Sliding sideways' : Math.abs(s.tilt) > C.maxTilt ? 'Tipped over' : '';
      s.state = why ? 'crashed' : 'landed'; s.why = why;
    }
    return s;
  }

  // The autopilot: classic control rules, no machine learning. This is the score an AI must beat.
  function autopilot(s) {
    const alive = s.known[0] + s.known[1] + s.known[2];
    if (!alive) return { throttle: 0, gimbal: 0 };
    const full = alive * C.thrust;
    // Fall fast, then brake at the last safe moment for the engines we still have
    const brake = Math.max(1.2, Math.min(full * 0.85, 26) - C.g), high = Math.max(0, s.y - 3);
    const want = -Math.sqrt(2 * brake * high) * 0.92 - 1.6;
    const ease = high > 0 ? 0.85 * brake * Math.min(1, s.vy / want) : 0;
    const throttle = (C.g + ease + 1.4 * (want - s.vy)) / (full * Math.max(0.6, Math.cos(s.tilt)));
    // Lean toward the pad, less and less near the ground
    const limit = s.y > 60 ? 0.38 : 0.13, thr = clamp(throttle, s.y > 90 && Math.abs(s.x + 3 * s.vx) > 12 ? 0.35 : 0, 1), acc = Math.max(4, full * thr);
    const wantTilt = clamp((-0.09 * s.x - 0.62 * s.vx) / acc, -limit, limit);
    return { throttle: thr, gimbal: steer(s, wantTilt, thr) };
  }
  // Swing the nozzles and fins to reach a tilt, cancelling the twist from dead engines
  function steer(s, wantTilt, thr) {
    const alive = s.known[0] + s.known[1] + s.known[2]; let trim = 0;
    s.known.forEach((e, i) => { trim += e * C.offsets[i] * C.offsetTurn; });
    const turn = 3 * (wantTilt - s.tilt) - 2.8 * s.spin;
    const power = alive * C.thrust * thr * C.gimbalTurn * C.maxGimbal + C.finTurn;
    return clamp((turn + C.thrust * thr * trim) / power, -1, 1);
  }
  // The careful autopilot: always brakes early, as if only one engine will be left.
  // Much safer, but it burns more fuel. A learned pilot should match its safety with less fuel.
  function carefulPilot(s) {
    if (!(s.known[0] + s.known[1] + s.known[2])) return { throttle: 0, gimbal: 0 };
    const safe = -Math.sqrt(2 * 3.2 * Math.max(0, s.y - 3)) - 1.6;
    const throttle = s.vy < safe ? 1 : autopilot(s).throttle;
    return { throttle, gimbal: steer(s, clamp((-0.09 * s.x - 0.62 * s.vx) / 12, -0.13, 0.13), throttle) };
  }
  function runMany(n, failures, pilot = autopilot) {
    let ok = 0, fuel = 0; const why = {};
    for (let i = 0; i < n; i++) {
      const s = create({ failures }), full = s.fuel;
      while (s.state === 'fly' && s.t < 120) step(s, 1 / 60, pilot(s));
      fuel += 1 - s.fuel / full;
      if (s.state === 'landed') ok++; else why[s.why || 'Timed out'] = (why[s.why || 'Timed out'] || 0) + 1;
    }
    return { n, ok, rate: ok / n, fuel: fuel / n, why };
  }
  const api = { C, create, step, steer, autopilot, carefulPilot, runMany };
  if (typeof module !== 'undefined') module.exports = api; else root.Sim = api;
})(typeof window !== 'undefined' ? window : globalThis);
