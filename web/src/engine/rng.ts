import { PI, cos, log } from "./math.ts";

export type RngState = readonly [number, number, number, number];

/** sfc32. Integer-only and its whole state is four numbers, so it can be saved and resumed. */
export class Rng {
  private a: number;
  private b: number;
  private c: number;
  private d: number;

  constructor(state: RngState) {
    [this.a, this.b, this.c, this.d] = state;
  }

  /** `stream` gives independent sequences for one seed, e.g. data versus initial weights. */
  static fromSeed(seed: number, stream = 0): Rng {
    const rng = new Rng([seed | 0, stream | 0, 0x9e3779b9 | 0, 1]);
    for (let i = 0; i < 20; i++) rng.uint32();
    return rng;
  }

  get state(): RngState {
    return [this.a, this.b, this.c, this.d];
  }

  uint32(): number {
    const t = (((this.a + this.b) | 0) + this.d) | 0;
    this.d = (this.d + 1) | 0;
    this.a = this.b ^ (this.b >>> 9);
    this.b = (this.c + (this.c << 3)) | 0;
    this.c = (this.c << 21) | (this.c >>> 11);
    this.c = (this.c + t) | 0;
    return t >>> 0;
  }

  /** Uniform in [0, 1). */
  uniform(): number {
    return this.uint32() / 4294967296;
  }

  integer(below: number): number {
    return Math.floor(this.uniform() * below);
  }

  normal(): number {
    const radius = Math.sqrt(-2 * log(1 - this.uniform()));
    return radius * cos(2 * PI * this.uniform());
  }
}
