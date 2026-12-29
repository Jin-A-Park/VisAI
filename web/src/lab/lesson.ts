import type { Settings } from "../engine/run.ts";

/** Everything specific to the first practice case. */
export interface Choice { readonly id: string; readonly label: string }
export interface Remedy extends Choice { readonly change: Partial<Settings> }

export const lesson = {
  scenario: "learning-rate",
  seed: 203,
  totalSteps: 4000,
  observeUntil: 1500,
  causes: [
    { id: "rate-high", label: "학습률이 너무 크다" },
    { id: "rate-low", label: "학습률이 너무 작다" },
    { id: "vanishing", label: "층이 깊어 기울기가 사라진다" },
    { id: "overfitting", label: "훈련 데이터를 외우고 있다 (과적합)" },
  ] as readonly Choice[],
  correctCause: "rate-high",
  evidence: [
    { id: "loss", label: "훈련 손실" },
    { id: "boundary", label: "결정 경계" },
    { id: "gradient", label: "층별 기울기" },
    { id: "neurons", label: "뉴런 지도" },
  ] as readonly Choice[],
  // "Switch to sigmoid" is left out on purpose: at step 50 it recovers this case on all eight seeds tried,
  // so it is not a wrong answer.
  remedies: [
    { id: "lower", label: "학습률을 2.75에서 0.1로 낮춘다", change: { learningRate: 0.1 } },
    { id: "raise", label: "학습률을 2.75에서 6으로 높인다", change: { learningRate: 6 } },
    { id: "decay", label: "가중치 감쇠 0.01을 추가한다", change: { weightDecay: 0.01 } },
  ] as readonly Remedy[],
} as const;
