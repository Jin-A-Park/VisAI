import type { Scenario } from "./types.ts";

export const overfitting: Scenario = {
  id: "overfitting",
  lesson: "훈련 손실이 줄어도 모델은 나빠질 수 있다",
  spec: {
    // Few points, some mislabeled: an unregularized network memorizes the mistakes.
    data: { kind: "moons", train: 80, valid: 400, noise: 0.12, labelNoise: 0.2 },
    hidden: [32, 32, 32],
    initGain: 1.414,
    batchSize: 32,
    settings: { learningRate: 0.3, weightDecay: 0, activation: "relu" },
  },
  totalSteps: 8000,
  // Compared with the same seed left alone, because how hard the data is varies between seeds.
  recovery: { kind: "loss-vs-neglect", atMost: 0.65 },
  arms: [
    { id: "neglect", interventions: [], recovers: false },
    { id: "weight-decay", interventions: [{ step: 3000, change: { weightDecay: 0.01 } }], recovers: true },
    { id: "lower-learning-rate", interventions: [{ step: 3000, change: { learningRate: 0.03 } }], recovers: false },
  ],
};
