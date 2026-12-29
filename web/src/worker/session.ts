import { type Metrics, Run, type Settings } from "../engine/run.ts";
import { scenarios } from "../scenarios/index.ts";

export type Command =
  /** Start over with one run, named "neglect". */
  | { type: "open"; scenario: string; seed: number }
  /** Continue a copy of `from` with a changed setting. Both runs then advance together. */
  | { type: "branch"; from: string; id: string; step: number; change: Partial<Settings> }
  /** Train every run up to `to`, reporting metrics on the way. */
  | { type: "advance"; to: number }
  | { type: "pause" }
  /** Look at one run at any step it has reached. */
  | { type: "inspect"; run: string; step: number; gridSize: number };

export type Report =
  | { type: "metrics"; run: string; metrics: Metrics }
  | { type: "stopped"; step: number }
  | { type: "inspection"; run: string; step: number; grid: Float32Array }
  | { type: "error"; message: string };

/** Metrics are recorded every 5 steps up to 300, where runs change fastest, then every 20. */
export function nextRecord(step: number): number {
  const every = step < 300 ? 5 : 20;
  return (Math.floor(step / every) + 1) * every;
}

/** Commands wait at most about this long, because they are handled between slices. */
const SLICE_MS = 12;
const GRID_EXTENT = 1.6;

/** Runs in the worker. `defer` must let waiting messages in before it calls back. */
export function createSession(post: (report: Report) => void, defer: (callback: () => void) => void) {
  /** `reached` is how far a run has been reported; inspecting may leave the run itself elsewhere. */
  let runs = new Map<string, { run: Run; reached: number }>();
  let target = 0;
  let scheduled = false;

  const find = (id: string) => {
    const entry = runs.get(id);
    if (!entry) throw new Error(`no run named ${id}`);
    return entry;
  };
  const report = (id: string, run: Run) => post({ type: "metrics", run: id, metrics: run.measure() });

  /** One recording interval for whichever run is furthest behind, so branches stay level. */
  function work(): boolean {
    let behind: [string, { run: Run; reached: number }] | undefined;
    for (const item of runs) if (!behind || item[1].reached < behind[1].reached) behind = item;
    if (!behind || behind[1].reached >= target) return false;
    const [id, entry] = behind;
    entry.reached = Math.min(nextRecord(entry.reached), target);
    report(id, entry.run.seek(entry.reached));
    return true;
  }

  function slice(): void {
    scheduled = false;
    const end = performance.now() + SLICE_MS;
    while (performance.now() < end) {
      if (!work()) return post({ type: "stopped", step: target });
    }
    schedule();
  }

  function schedule(): void {
    if (scheduled) return;
    scheduled = true;
    defer(slice);
  }

  function execute(command: Command): void {
    if (command.type === "open") {
      const scenario = scenarios.find((s) => s.id === command.scenario);
      if (!scenario) throw new Error(`no scenario named ${command.scenario}`);
      const run = new Run(scenario.spec, command.seed);
      runs = new Map([["neglect", { run, reached: 0 }]]);
      target = 0;
      report("neglect", run);
    } else if (command.type === "branch") {
      const source = find(command.from);
      if (runs.has(command.id)) throw new Error(`run ${command.id} already exists`);
      if (command.step > source.reached) throw new RangeError(`${command.from} has not reached step ${command.step}`);
      const run = source.run.branch(command.step, command.change);
      runs.set(command.id, { run, reached: command.step });
      report(command.id, run);
    } else if (command.type === "advance") {
      target = command.to;
      schedule();
    } else if (command.type === "pause") {
      target = Math.min(target, Math.max(0, ...[...runs.values()].map((r) => r.reached)));
    } else {
      const { run, reached } = find(command.run);
      if (command.step > reached) throw new RangeError(`${command.run} has not reached step ${command.step}`);
      run.seek(command.step);
      post({ type: "inspection", run: command.run, step: command.step, grid: run.boundary(command.gridSize, GRID_EXTENT) });
    }
  }

  return (command: Command): void => {
    try {
      execute(command);
    } catch (error) {
      post({ type: "error", message: error instanceof Error ? error.message : String(error) });
    }
  };
}
