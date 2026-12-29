import type { Metrics } from "../engine/run.ts";
import type { Point } from "./timeline.ts";

export interface Summary {
  readonly step: number;
  readonly loss: number;
  readonly accuracy: number;
  /** Weight gradient norm per layer, input side first. */
  readonly gradients: readonly number[];
  /** Share of training samples each hidden neuron responds to, layer by layer. */
  readonly neurons: ArrayLike<number>;
  readonly dead: number;
}

export function summarize({ step, train, valid, gradientNorms }: Metrics): Summary {
  const neurons = train.responsive.flatMap((layer) => [...layer]);
  const dead = neurons.filter((share) => share === 0).length;
  return { step, loss: train.loss, accuracy: valid.accuracy, gradients: gradientNorms, neurons, dead };
}

/**
 * Order that puts the longest-dead neurons first within each layer, so that deaths line up.
 * It needs the finished record, so it cannot be used while a run is still being watched.
 */
export function deathOrder(records: readonly Summary[], layers: readonly number[]): number[] {
  const total = layers.reduce((a, b) => a + b, 0);
  const dead = Array.from({ length: total }, (_, n) => records.filter((r) => r.neurons[n] === 0).length);
  let from = 0;
  return layers.flatMap((size) => {
    const layer = Array.from({ length: size }, (_, i) => from + i).sort((a, b) => dead[b] - dead[a]);
    from += size;
    return layer;
  });
}

/** Metrics per run, in step order. */
export class Records {
  private readonly runs = new Map<string, Summary[]>();

  add(run: string, summary: Summary): void {
    const list = this.runs.get(run);
    if (list) list.push(summary);
    else this.runs.set(run, [summary]);
  }

  get(run: string): readonly Summary[] { return this.runs.get(run) ?? []; }

  reached(run: string): number { return this.get(run).at(-1)?.step ?? 0; }

  /** The latest record at or before `step`. */
  at(run: string, step: number): Summary | undefined {
    return this.get(run)[this.countUpTo(run, step) - 1];
  }

  points(run: string, key: "loss" | "accuracy" | "dead", from: number, to: number): Point[] {
    // Called for every chart on every frame, so skip straight to the range instead of scanning.
    return this.get(run).slice(this.countUpTo(run, from - 1), this.countUpTo(run, to))
      .map((s) => ({ step: s.step, value: s[key] }));
  }

  private countUpTo(run: string, step: number): number {
    const list = this.get(run);
    let low = 0;
    let high = list.length;
    while (low < high) {
      const middle = (low + high) >> 1;
      if (list[middle].step <= step) low = middle + 1;
      else high = middle;
    }
    return low;
  }
}
