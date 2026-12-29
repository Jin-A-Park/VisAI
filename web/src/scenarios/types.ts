import type { Intervention, RunSpec } from "../engine/run.ts";

export interface Arm {
  readonly id: string;
  readonly interventions: readonly Intervention[];
  /** Whether the run should meet the scenario's recovery rule at the end. */
  readonly recovers: boolean;
}

export type Recovery =
  | { readonly kind: "accuracy"; readonly atLeast: number }
  /** Validation loss as a fraction of what the neglected run with the same seed ends at. */
  | { readonly kind: "loss-vs-neglect"; readonly atMost: number };

export interface Final {
  readonly validAccuracy: number;
  readonly validLoss: number;
}

export function hasRecovered(rule: Recovery, run: Final, neglect: Final): boolean {
  return rule.kind === "accuracy"
    ? run.validAccuracy >= rule.atLeast
    : run.validLoss <= rule.atMost * neglect.validLoss;
}

export interface Scenario {
  readonly id: string;
  /** What the learner should take away. */
  readonly lesson: string;
  readonly spec: RunSpec;
  readonly totalSteps: number;
  readonly recovery: Recovery;
  /** The first is always "neglect", the run left alone. */
  readonly arms: readonly Arm[];
}
