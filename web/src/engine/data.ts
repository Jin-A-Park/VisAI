import { PI, cos, sin } from "./math.ts";
import { Rng } from "./rng.ts";

/** Points in the plane with a 0/1 label. `x` holds x0, y0, x1, y1, ... */
export interface Dataset {
  readonly x: Float64Array;
  readonly y: Uint8Array;
}

export interface DataSpec {
  readonly kind: "spiral" | "moons" | "circles";
  readonly train: number;
  readonly valid: number;
  /** Standard deviation of the noise added to each coordinate. */
  readonly noise: number;
  /** Share of training labels that are flipped. Validation labels stay clean. */
  readonly labelNoise?: number;
  /** Rotations of each spiral arm. */
  readonly turns?: number;
}

function point(spec: DataSpec, label: number, rng: Rng): [number, number] {
  const t = rng.uniform();
  if (spec.kind === "spiral") {
    const angle = t * (spec.turns ?? 1) * 2 * PI + label * PI;
    const radius = 0.1 + 0.9 * t;
    return [radius * cos(angle), radius * sin(angle)];
  }
  if (spec.kind === "circles") {
    const radius = label ? 0.4 : 1;
    return [radius * cos(2 * PI * t), radius * sin(2 * PI * t)];
  }
  const [x, y] = [cos(PI * t), sin(PI * t)];
  return label ? [0.5 - x, 0.25 - y] : [x - 0.5, y - 0.25];
}

function sample(spec: DataSpec, count: number, labelNoise: number, rng: Rng): Dataset {
  const x = new Float64Array(count * 2);
  const y = new Uint8Array(count);
  for (let i = 0; i < count; i++) {
    const label = i % 2;
    const [px, py] = point(spec, label, rng);
    x[2 * i] = px + spec.noise * rng.normal();
    x[2 * i + 1] = py + spec.noise * rng.normal();
    y[i] = label;
  }
  // Flip exactly the requested share, so the difficulty does not vary with the seed.
  const order = Array.from({ length: count }, (_, i) => i);
  for (let i = 0; i < Math.round(labelNoise * count); i++) {
    const j = i + rng.integer(count - i);
    [order[i], order[j]] = [order[j], order[i]];
    y[order[i]] ^= 1;
  }
  return { x, y };
}

export function makeData(spec: DataSpec, seed: number): { train: Dataset; valid: Dataset } {
  return {
    train: sample(spec, spec.train, spec.labelNoise ?? 0, Rng.fromSeed(seed, 1)),
    valid: sample(spec, spec.valid, 0, Rng.fromSeed(seed, 2)),
  };
}
