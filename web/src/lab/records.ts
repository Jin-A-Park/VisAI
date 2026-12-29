import type { Metrics } from "../engine/run.ts";
import type { Point } from "./timeline.ts";

export interface Summary {
  readonly step: number;
  readonly loss: number;
  readonly accuracy: number;
  readonly gradient: number;
  readonly dead: number;
}

export function summarize({ step, train, valid, gradientNorms }: Metrics): Summary {
  let dead = 0;
  for (const layer of train.responsive) for (const share of layer) if (share === 0) dead++;
  return { step, loss: train.loss, accuracy: valid.accuracy, gradient: gradientNorms[0], dead };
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

  points(run: string, key: Exclude<keyof Summary, "step">, from: number, to: number): Point[] {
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
