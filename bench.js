// Monte Carlo test of all three pilots. Run with: node bench.js 2000
const S = require('./sim.js'), { aiPilot } = require('./pilot.js'), n = +process.argv[2] || 2000;
for (const [name, pilot] of [['late braking', S.autopilot], ['careful', S.carefulPilot], ['AI pilot', aiPilot]])
  for (const f of [0, 1, 2]) {
    const r = S.runMany(n, f, pilot);
    console.log(`${name}, ${f} engines lost: ${(r.rate * 100).toFixed(1)}% landed, ${(r.fuel * 100).toFixed(0)}% of fuel used`);
  }
