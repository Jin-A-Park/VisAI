/**
 * exp, log, sin and cos built only from + - * /, whose results IEEE 754 fixes exactly.
 * Math.exp and friends may differ in the last bit between browsers, and training
 * amplifies that until the same seed gives a different run.
 */

const LN2_HI = 0.6931471803691238; // trailing zero bits, so k * LN2_HI is exact
const LN2_LO = 1.9082149292705877e-10;
export const LN2 = 0.6931471805599453;
export const PI = 3.141592653589793;

const POW2 = new Float64Array(2098); // POW2[k + 1074] = 2^k for k in -1074..1023
POW2[1074] = 1;
for (let k = 1; k <= 1023; k++) POW2[1074 + k] = POW2[1073 + k] * 2;
for (let k = 1; k <= 1074; k++) POW2[1074 - k] = POW2[1075 - k] / 2;

export function exp(x: number): number {
  if (x !== x) return x;
  if (x > 709.7) return Infinity;
  if (x < -745) return 0;
  const k = Math.round(x / LN2);
  const r = x - k * LN2_HI - k * LN2_LO;
  let sum = 1;
  for (let n = 13; n >= 1; n--) sum = 1 + (sum * r) / n;
  return k > 1023 ? sum * 2 * POW2[1073 + k] : sum * POW2[1074 + k];
}

/** Natural log of 1 + u, for u in [0, 1]. */
export function log1p(u: number): number {
  const s = u / (2 + u);
  const s2 = s * s;
  let sum = 0;
  for (let n = 35; n >= 1; n -= 2) sum = sum * s2 + 1 / n;
  return 2 * s * sum;
}

/** Natural log for x > 0. */
export function log(x: number): number {
  if (!(x > 0)) return x === 0 ? -Infinity : NaN;
  if (x === Infinity) return x;
  let k = 0;
  while (x < 1) { x *= 2; k--; }
  while (x >= 2) { x /= 2; k++; }
  return k * LN2 + log1p(x - 1);
}

export function sin(x: number): number {
  const r = x - Math.round(x / (2 * PI)) * 2 * PI;
  let sum = 1;
  for (let n = 28; n >= 2; n -= 2) sum = 1 - (sum * r * r) / (n * (n + 1));
  return r * sum;
}

export function cos(x: number): number {
  return sin(x + PI / 2);
}

export function sigmoid(z: number): number {
  return z >= 0 ? 1 / (1 + exp(-z)) : 1 - 1 / (1 + exp(z));
}
