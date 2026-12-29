import { availableParallelism } from "node:os";
import { Worker, isMainThread, parentPort } from "node:worker_threads";
import { type Intervention, Run, type RunSpec } from "../src/engine/run.ts";

export interface Job {
  readonly spec: RunSpec;
  readonly seed: number;
  readonly steps: number;
  readonly interventions: readonly Intervention[];
}

export interface Outcome {
  readonly trainAccuracy: number;
  readonly validAccuracy: number;
  readonly validLoss: number;
  /** Share of hidden neurons that respond to no training sample. */
  readonly deadShare: number;
  readonly gradientNorms: number[];
}

function runJob({ spec, seed, steps, interventions }: Job): Outcome {
  const { train, valid, gradientNorms } = new Run(spec, seed, interventions).seek(steps).measure();
  const neurons = train.responsive.flatMap((layer) => [...layer]);
  return {
    trainAccuracy: train.accuracy,
    validAccuracy: valid.accuracy,
    validLoss: valid.loss,
    deadShare: neurons.filter((share) => share === 0).length / neurons.length,
    gradientNorms,
  };
}

/** Run jobs on all but two cores. Results come back in job order. */
export async function runAll(jobs: readonly Job[]): Promise<Outcome[]> {
  const results: Outcome[] = new Array(jobs.length);
  let next = 0;
  const size = Math.min(jobs.length, Math.max(1, availableParallelism() - 2));
  await Promise.all(Array.from({ length: size }, () => new Promise<void>((resolve, reject) => {
    const worker = new Worker(new URL(import.meta.url));
    let current = -1;
    const advance = () => {
      if (next === jobs.length) return void worker.terminate().then(() => resolve());
      current = next++;
      worker.postMessage(jobs[current]);
    };
    worker.on("message", (outcome: Outcome) => { results[current] = outcome; advance(); });
    worker.on("error", reject);
    advance();
  })));
  return results;
}

if (!isMainThread) parentPort!.on("message", (job: Job) => parentPort!.postMessage(runJob(job)));
