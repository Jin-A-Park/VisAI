import { expect, it, test } from "vitest";
import { EXPECTED_FINGERPRINT, fingerprint } from "../src/engine/fingerprint.ts";
import { Run } from "../src/engine/run.ts";
import { hasRecovered, scenarios } from "../src/scenarios/index.ts";

test("training matches the recorded fingerprint", () => {
  expect(fingerprint()).toBe(EXPECTED_FINGERPRINT);
});

// One seed each as a quick check. `npm run validate` covers the 20 held-out seeds.
it.each(scenarios.map((s) => [s.id, s] as const))("%s ends as intended for seed 201", (_, scenario) => {
  const finals = scenario.arms.map(({ interventions }) => {
    const { valid } = new Run(scenario.spec, 201, interventions).seek(scenario.totalSteps).measure();
    return { validAccuracy: valid.accuracy, validLoss: valid.loss };
  });
  expect(scenario.arms[0].id).toBe("neglect");
  expect(finals.map((final) => hasRecovered(scenario.recovery, final, finals[0])))
    .toEqual(scenario.arms.map((arm) => arm.recovers));
}, 30_000);

test("the sigmoid network stalls because gradients vanish toward the input", () => {
  const { spec } = scenarios.find((s) => s.id === "vanishing-gradient")!;
  for (const seed of [201, 202, 203]) {
    const run = new Run(spec, seed).seek(500);
    const share = (r: Run) => {
      const { gradientNorms } = r.measure();
      return gradientNorms[0] / gradientNorms[gradientNorms.length - 1];
    };
    expect(share(run)).toBeLessThan(0.1);
    expect(share(run.branch(500, { activation: "relu" }))).toBeGreaterThan(5 * share(run));
  }
});
