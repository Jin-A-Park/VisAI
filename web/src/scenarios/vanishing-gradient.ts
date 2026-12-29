import type { Scenario } from "./types.ts";

export const vanishingGradient: Scenario = {
  id: "vanishing-gradient",
  lesson: "증상이 아니라 원인에 맞는 처방을 골라야 한다",
  spec: {
    data: { kind: "spiral", train: 200, valid: 200, noise: 0.02, turns: 1 },
    hidden: [12, 12, 12, 12],
    // The outcome is sensitive to this: larger initial weights let a higher learning rate work too.
    initGain: 1,
    batchSize: 32,
    settings: { learningRate: 0.1, weightDecay: 0, activation: "sigmoid" },
  },
  totalSteps: 3000,
  recovery: { kind: "accuracy", atLeast: 0.95 },
  arms: [
    { id: "neglect", interventions: [], recovers: false },
    { id: "relu", interventions: [{ step: 500, change: { activation: "relu" } }], recovers: true },
    { id: "higher-learning-rate", interventions: [{ step: 500, change: { learningRate: 1 } }], recovers: false },
  ],
};
