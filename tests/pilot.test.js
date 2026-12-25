// Run with: node --test
const test = require('node:test'), assert = require('node:assert');
const S = require('../sim.js'), { observe, think, aiPilot } = require('../pilot.js');

test('the AI sees 12 numbers and answers with 2', () => {
  const out = think(observe(S.create()));
  assert.equal(observe(S.create()).length, 12);
  assert.equal(out.length, 2);
  assert.ok(out.every(Number.isFinite));
});
for (const failures of [0, 1, 2])
  test(`the AI lands reliably with ${failures} engines lost`, () => {
    assert.ok(S.runMany(200, failures, aiPilot).rate > 0.97);
  });
test('with two engines lost, the AI beats the pilot that brakes late', () => {
  assert.ok(S.runMany(200, 2, aiPilot).rate > S.runMany(200, 2).rate + 0.3);
});
