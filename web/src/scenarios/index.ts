import { learningRate } from "./learning-rate.ts";
import { overfitting } from "./overfitting.ts";
import type { Scenario } from "./types.ts";
import { vanishingGradient } from "./vanishing-gradient.ts";

export { type Arm, type Scenario, hasRecovered } from "./types.ts";
export const scenarios: readonly Scenario[] = [learningRate, vanishingGradient, overfitting];
