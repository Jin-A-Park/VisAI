import type { Scenario } from "./types.ts";

const cure = { learningRate: 0.1 };

export const learningRate: Scenario = {
  id: "learning-rate",
  lesson: "맞는 처방도 늦으면 듣지 않는다",
  spec: {
    data: { kind: "spiral", train: 200, valid: 200, noise: 0.02, turns: 1 },
    hidden: [32, 32],
    initGain: 1.414,
    batchSize: 32,
    settings: { learningRate: 2.75, weightDecay: 0, activation: "relu" },
  },
  totalSteps: 4000,
  recovery: { kind: "accuracy", atLeast: 0.95 },
  arms: [
    { id: "neglect", interventions: [], recovers: false },
    { id: "early", interventions: [{ step: 50, change: cure }], recovers: true },
    { id: "late", interventions: [{ step: 1500, change: cure }], recovers: false },
  ],
};
