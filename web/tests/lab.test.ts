import { expect, test } from "vitest";
import { Run } from "../src/engine/run.ts";
import { lesson } from "../src/lab/lesson.ts";
import { Records, deathOrder, summarize } from "../src/lab/records.ts";
import { type Action, initialState, reduce } from "../src/lab/state.ts";
import { scenarios } from "../src/scenarios/index.ts";

const answers: Action[] = [
  { type: "observed" },
  { type: "diagnosed", cause: "rate-high", evidence: "neurons" },
  { type: "intervened", step: 80, remedy: "lower" },
];

test("phases follow in order and a retry keeps earlier attempts", () => {
  let state = answers.reduce(reduce, initialState);
  expect(state.phase).toBe("compare");
  state = reduce(reduce(state, { type: "retry" }), { type: "intervened", step: 800, remedy: "lower" });
  expect(state.attempts.map((a) => [a.run, a.step])).toEqual([["attempt-1", 80], ["attempt-2", 800]]);
  expect(state.cause).toBe("rate-high");
});

test("actions from another phase are ignored", () => {
  expect(reduce(initialState, answers[2])).toBe(initialState);
  expect(reduce(initialState, { type: "retry" })).toBe(initialState);
});

test("records return the latest value at or before a step", () => {
  const records = new Records();
  for (const step of [0, 5, 10]) records.add("a", { step, loss: step, accuracy: 0, gradients: [], neurons: [], dead: 0 });
  expect([0, 4, 5, 9, 99].map((s) => records.at("a", s)?.step)).toEqual([0, 0, 5, 5, 10]);
  expect(records.at("missing", 5)).toBeUndefined();
  expect(records.points("a", "loss", 5, 10)).toEqual([{ step: 5, value: 5 }, { step: 10, value: 10 }]);
});

test("neurons are ordered by time spent dead, within their own layer", () => {
  const at = (step: number, neurons: number[]) => ({ step, loss: 0, accuracy: 0, gradients: [], neurons, dead: 0 });
  expect(deathOrder([at(0, [1, 0, 1, 1]), at(5, [1, 0, 1, 0]), at(10, [1, 0, 1, 0])], [2, 2])).toEqual([1, 0, 3, 2]);
});

test("in the practice case only the right remedy, given early, recovers", () => {
  const { spec } = scenarios.find((s) => s.id === lesson.scenario)!;
  const run = new Run(spec, lesson.seed);
  const accuracy = (step: number, id: string) => summarize(
    run.branch(step, lesson.remedies.find((r) => r.id === id)!.change).seek(lesson.totalSteps).measure()).accuracy;
  expect(accuracy(80, "lower")).toBeGreaterThan(0.95);
  for (const [step, id] of [[500, "lower"], [80, "raise"], [80, "decay"]] as const) {
    expect(accuracy(step, id)).toBeLessThan(0.8);
  }
}, 30_000);
