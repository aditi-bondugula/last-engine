// Run with: node --test
const test = require('node:test'), assert = require('node:assert');
const S = require('../sim.js');
const fly = (s, input, secs) => { for (let i = 0; i < secs * 60; i++) S.step(s, 1 / 60, input); return s; };

test('with engines off the rocket falls and crashes', () => {
  assert.equal(fly(S.create(), { throttle: 0, gimbal: 0 }, 60).state, 'crashed');
});
test('all three engines can slow the fall', () => {
  const s = S.create({ failures: 0 }), before = s.vy;
  assert.ok(fly(s, { throttle: 1, gimbal: 0 }, 1).vy > before);
});
test('losing a side engine twists the rocket', () => {
  const s = S.create({ failures: 0 }); s.tilt = 0; s.engines = [1, 1, 0];
  assert.ok(Math.abs(fly(s, { throttle: 1, gimbal: 0 }, 1).spin) > 0.03);
});
test('no thrust once fuel runs out', () => {
  const s = S.create(); s.fuel = 0; S.step(s, 1 / 60, { throttle: 1, gimbal: 0 });
  assert.equal(s.throttle, 0);
});
test('the autopilot lands reliably when nothing breaks', () => {
  assert.ok(S.runMany(200, 0).rate > 0.9);
});
test('the careful autopilot survives losing two engines', () => {
  assert.ok(S.runMany(200, 2, S.carefulPilot).rate > 0.9);
});
test('every engine is equally likely to fail', () => {
  const count = [0, 0, 0];
  for (let i = 0; i < 30000; i++) count[S.create({ failures: 1 }).plan[0].engine]++;
  assert.ok(count.every(c => Math.abs(c / 30000 - 1 / 3) < 0.02), `got ${count}`);
});
