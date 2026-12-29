import { expect, test } from "vitest";
import { Run } from "../src/engine/run.ts";
import { scenarios } from "../src/scenarios/index.ts";
import { type Command, type Report, GRID_EXTENT, createSession, nextRecord } from "../src/worker/session.ts";

/** A session whose deferred work runs only when the test asks. */
function start(...commands: Command[]) {
  const reports: Report[] = [];
  const queue: (() => void)[] = [];
  const send = createSession((r) => reports.push(r), (callback) => queue.push(callback));
  commands.forEach(send);
  return { reports, send, slice: () => queue.shift()?.(), finish: () => { while (queue.length) queue.shift()!(); } };
}

const open: Command = { type: "open", scenario: "learning-rate", seed: 1 };
const steps = (reports: Report[], run: string) =>
  reports.flatMap((r) => (r.type === "metrics" && r.run === run ? [r.metrics.step] : []));

test("treated and neglected runs advance together with the engine's own numbers", () => {
  const s = start(open, { type: "advance", to: 100 });
  s.finish();
  s.send({ type: "branch", from: "neglect", id: "mine", step: 52, change: { learningRate: 0.1 } });
  s.send({ type: "advance", to: 200 });
  s.finish();
  const everyFive = (from: number) => Array.from({ length: (200 - from) / 5 + 1 }, (_, i) => from + i * 5);
  expect(steps(s.reports, "neglect")).toEqual(everyFive(0));
  // Off the grid at the branch, then on the same steps as the neglected run.
  expect(steps(s.reports, "mine")).toEqual([52, ...everyFive(55)]);
  const last = s.reports.findLast((r) => r.type === "metrics" && r.run === "mine");
  const direct = new Run(scenarios[0].spec, 1, [{ step: 52, change: { learningRate: 0.1 } }]).seek(200);
  expect(last).toEqual({ type: "metrics", run: "mine", metrics: direct.measure() });
});

test("early steps are recorded more densely", () => {
  expect([0, 5, 52, 295, 300, 310, 3980].map(nextRecord)).toEqual([5, 10, 55, 300, 320, 320, 4000]);
});

test("inspecting the past does not disturb training", () => {
  const plain = start(open, { type: "advance", to: 300 });
  plain.finish();
  const s = start(open, { type: "advance", to: 160 });
  s.finish();
  s.send({ type: "inspect", run: "neglect", step: 33, gridSize: 8 });
  s.send({ type: "advance", to: 300 });
  s.finish();
  const metrics = (reports: Report[]) => reports.filter((r) => r.type === "metrics");
  expect(metrics(s.reports)).toEqual(metrics(plain.reports));
  // Step 33 was not recorded; the latest record before it is 30.
  const { spec } = scenarios[0];
  const past = new Run(spec, 1).seek(30);
  expect(s.reports.find((r) => r.type === "inspection")).toEqual({
    type: "inspection", run: "neglect", step: 30, grid: past.network.grid(past.params, "relu", 8, GRID_EXTENT),
  });
});

test("pause takes effect between slices and training can continue", () => {
  const s = start(open, { type: "advance", to: 4000 });
  s.slice();
  s.send({ type: "pause" });
  s.finish();
  const reached = steps(s.reports, "neglect").at(-1)!;
  expect(reached).toBeLessThan(4000);
  expect(s.reports.at(-1)).toEqual({ type: "stopped", step: reached });
  s.send({ type: "advance", to: reached + 20 });
  s.finish();
  expect(steps(s.reports, "neglect").at(-1)).toBe(reached + 20);
});

test("invalid commands are reported, not thrown", () => {
  const s = start(open,
    { type: "branch", from: "neglect", id: "x", step: 10, change: {} },
    { type: "inspect", run: "missing", step: 0, gridSize: 4 },
    { type: "open", scenario: "nope", seed: 1 });
  expect(s.reports.filter((r) => r.type === "error")).toHaveLength(3);
});
