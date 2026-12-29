import { describe, expect, it, test } from "vitest";
import { makeData } from "../src/engine/data.ts";
import * as m from "../src/engine/math.ts";
import { type Activation, Network } from "../src/engine/network.ts";
import { Rng } from "../src/engine/rng.ts";
import { Run, type RunSpec } from "../src/engine/run.ts";

const spec: RunSpec = {
  data: { kind: "spiral", train: 60, valid: 40, noise: 0.03 },
  hidden: [8, 8],
  initGain: 1.4,
  batchSize: 16,
  settings: { learningRate: 0.1, weightDecay: 0.001, activation: "relu" },
};

test("math functions match the platform's to within rounding", () => {
  for (let x = -40; x <= 40; x += 0.0371) {
    expect(Math.abs(m.exp(x) / Math.exp(x) - 1)).toBeLessThan(1e-14);
    expect(Math.abs(m.sin(x) - Math.sin(x))).toBeLessThan(1e-13);
    expect(Math.abs(m.cos(x) - Math.cos(x))).toBeLessThan(1e-13);
    const positive = Math.exp(x);
    expect(Math.abs(m.log(positive) - Math.log(positive))).toBeLessThan(1e-13);
  }
  expect([m.exp(1000), m.exp(-1000), m.log(0)]).toEqual([Infinity, 0, -Infinity]);
  expect(m.exp(NaN)).toBeNaN();
});

test("random numbers have the right mean and spread", () => {
  const rng = Rng.fromSeed(1);
  const draws = Array.from({ length: 50_000 }, () => rng.normal());
  const mean = draws.reduce((a, b) => a + b) / draws.length;
  const variance = draws.reduce((a, b) => a + (b - mean) ** 2, 0) / draws.length;
  expect(Math.abs(mean)).toBeLessThan(0.02);
  expect(Math.abs(variance - 1)).toBeLessThan(0.03);
});

test("exactly the requested share of training labels is flipped", () => {
  const clean = makeData({ kind: "moons", train: 50, valid: 50, noise: 0.1 }, 7);
  const noisy = makeData({ kind: "moons", train: 50, valid: 50, noise: 0.1, labelNoise: 0.2 }, 7);
  const flipped = (a: Uint8Array, b: Uint8Array) => a.filter((v, i) => v !== b[i]).length;
  expect(flipped(noisy.train.y, clean.train.y)).toBe(10);
  expect(flipped(noisy.valid.y, clean.valid.y)).toBe(0);
});

describe("backward", () => {
  it.each<Activation>(["relu", "sigmoid", "tanh"])("matches numerical differentiation for %s", (activation) => {
    const network = new Network([6, 5, 4]);
    const params = network.initialize(1.4, Rng.fromSeed(3));
    // With zero biases, a sample whose layer is all off puts the next ReLU exactly at 0, where it has no slope.
    const rng = Rng.fromSeed(9);
    for (const { biases, outputs } of network.layers) {
      for (let i = biases; i < biases + outputs; i++) params[i] = 0.1 * rng.normal();
    }
    const { train } = makeData(spec.data, 3);
    const decay = 0.01;
    const gradient = new Float64Array(params.length);
    const scratch = new Float64Array(params.length);
    network.backward(params, activation, train, gradient, decay);

    const objective = () => {
      let penalty = 0;
      for (const { weights, biases } of network.layers) {
        for (let i = weights; i < biases; i++) penalty += params[i] ** 2;
      }
      return network.backward(params, activation, train, scratch) + (decay / 2) * penalty;
    };
    const h = 1e-6;
    let worst = 0;
    for (let i = 0; i < params.length; i++) {
      const original = params[i];
      params[i] = original + h;
      const up = objective();
      params[i] = original - h;
      const down = objective();
      params[i] = original;
      worst = Math.max(worst, Math.abs((up - down) / (2 * h) - gradient[i]));
    }
    expect(worst).toBeLessThan(1e-7);
  });
});

describe("Run", () => {
  const at = (run: Run, step: number) => run.seek(step).params.slice();

  it("learns", () => {
    const run = new Run(spec, 1);
    const before = run.measure().train.loss;
    expect(run.seek(2000).measure().train.loss).toBeLessThan(before / 2);
  });

  it("replays any earlier step bit for bit", () => {
    const run = new Run(spec, 1);
    const steps = [0, 1, 99, 100, 101, 250, 437];
    const first = steps.map((s) => at(run, s));
    const metrics = run.measure();
    run.seek(900);
    for (const i of [3, 0, 6, 2, 5, 1, 4]) expect(at(run, steps[i])).toEqual(first[i]);
    expect(run.seek(437).measure()).toEqual(metrics);
  });

  it.each([0, 100, 150])("branches at step %i without touching the original", (step) => {
    const expected = at(new Run(spec, 1), 500);
    const run = new Run(spec, 1).seek(320);
    const branch = run.branch(step, { learningRate: 0.01 });
    expect(branch.step).toBe(step);
    expect(branch.params).toEqual(at(new Run(spec, 1), step));
    branch.seek(500);
    expect(run.step).toBe(320);
    expect(at(run, 500)).toEqual(expected);
    expect(branch.params).not.toEqual(expected);
    // Same result as a run that had the intervention from the start.
    const scratch = new Run(spec, 1, [{ step, change: { learningRate: 0.01 } }]);
    expect(at(scratch, 500)).toEqual(branch.params);
  });

  it("gives an unchanged branch the same future", () => {
    const run = new Run(spec, 1);
    expect(at(run.branch(130, {}), 400)).toEqual(at(run, 400));
  });

  it("replays correctly across a branch's own intervention", () => {
    const branch = new Run(spec, 1).branch(100, { activation: "tanh" });
    const late = at(branch, 350);
    expect(branch.seek(60).settings.activation).toBe("relu");
    expect(at(branch, 350)).toEqual(late);
    const twice = branch.branch(200, { learningRate: 0.5 });
    expect(twice.seek(250).settings).toEqual({ learningRate: 0.5, weightDecay: 0.001, activation: "tanh" });
  });
});
