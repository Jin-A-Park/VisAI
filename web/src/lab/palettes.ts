import { scaleLog } from "d3-scale";
import { cssColor, mix } from "./theme.ts";

/** The same range at every step and for both runs, so one colour always means one value. */
export const GRADIENT_RANGE = [1e-4, 1] as const;

export function gradientPalette() {
  const stops = [1, 2, 3, 4, 5].map((i) => cssColor(`--ramp-${i}`));
  const share = scaleLog().domain(GRADIENT_RANGE).range([0, 1]).clamp(true);
  return (value: number) => mix(stops, value > 0 ? share(value) : 0);
}

/** Dead neurons get their own colour rather than the end of the scale: 0 differs in kind from "rarely". */
export function neuronPalette() {
  const dead = cssColor("--dead");
  const stops = [cssColor("--ramp-1"), cssColor("--ramp-3")];
  return (share: number) => (share === 0 ? dead : mix(stops, share));
}

/** Dead or alive only. */
export function deathPalette() {
  const [dead, alive] = [cssColor("--dead"), cssColor("--ramp-1")];
  return (share: number) => (share === 0 ? dead : alive);
}
