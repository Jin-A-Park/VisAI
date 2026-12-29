/**
 * Does each scenario teach what it claims? A seed passes only if every arm, including the
 * wrong remedies, ends as expected. At least 18 of 20 seeds must pass.
 *
 *   node scripts/validate.ts                  held-out seeds 201-220, writes validation/<scenario>.json
 *   node scripts/validate.ts --explore [id]   seeds 1-20, for tuning settings; writes nothing
 *
 * After changing a scenario because of a held-out result, those seeds are no longer held out:
 * move HELD_OUT to an unused range. Used so far: 101-120 (overfitting failed with 16/20).
 */
import { mkdirSync, writeFileSync } from "node:fs";
import { hasRecovered, scenarios } from "../src/scenarios/index.ts";
import { runAll } from "./pool.ts";

const REQUIRED = 18;
const HELD_OUT = 201;
const args = process.argv.slice(2);
const explore = args.includes("--explore");
const only = args.find((arg) => !arg.startsWith("--"));
const chosen = scenarios.filter((s) => !only || s.id === only);
if (chosen.length === 0) throw new Error(`unknown scenario ${only}`);
const seeds = Array.from({ length: 20 }, (_, i) => (explore ? 1 : HELD_OUT) + i);

const outcomes = await runAll(chosen.flatMap((s) => s.arms.flatMap((arm) => seeds.map((seed) => (
  { spec: s.spec, seed, steps: s.totalSteps, interventions: arm.interventions })))));

let next = 0;
for (const scenario of chosen) {
  const arms = scenario.arms.map((arm) => ({
    ...arm, results: seeds.map((seed) => ({ seed, ...outcomes[next++] })),
  }));
  const recovered = (arm: (typeof arms)[number], i: number) =>
    hasRecovered(scenario.recovery, arm.results[i], arms[0].results[i]);
  const passed = seeds.filter((_, i) => arms.every((arm) => recovered(arm, i) === arm.recovers));
  const ok = passed.length >= REQUIRED;
  if (!ok) process.exitCode = 1;

  console.log(`\n${scenario.id}: ${passed.length}/20 seeds as intended ${ok ? "PASS" : "FAIL"}`);
  const median = (values: number[]) => {
    const sorted = [...values].sort((a, b) => a - b);
    return ((sorted[9] + sorted[10]) / 2).toFixed(3);
  };
  for (const arm of arms) {
    const { id, recovers, results } = arm;
    const count = seeds.filter((_, i) => recovered(arm, i)).length;
    console.log(`  ${id.padEnd(22)} recovered ${String(count).padStart(2)}/20 (expected ${recovers ? "yes" : "no"})`
      + `  median validation accuracy ${median(results.map((r) => r.validAccuracy))}, loss ${median(results.map((r) => r.validLoss))}`);
  }
  if (!explore) {
    mkdirSync("validation", { recursive: true });
    const { id, spec, totalSteps, recovery } = scenario;
    writeFileSync(`validation/${id}.json`,
      JSON.stringify({ id, spec, totalSteps, recovery, passedSeeds: passed, arms }, null, 1) + "\n");
  }
}
