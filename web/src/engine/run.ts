import { type DataSpec, type Dataset, makeData } from "./data.ts";
import { type Activation, type Evaluation, Network } from "./network.ts";
import { Rng, type RngState } from "./rng.ts";

/** What a learner can change while training is under way. */
export interface Settings {
  readonly learningRate: number;
  readonly weightDecay: number;
  readonly activation: Activation;
}

export interface RunSpec {
  readonly data: DataSpec;
  readonly hidden: readonly number[];
  readonly initGain: number;
  readonly batchSize: number;
  readonly settings: Settings;
}

/** Applied after `step` updates have been made, before the next one. */
export interface Intervention {
  readonly step: number;
  readonly change: Partial<Settings>;
}

interface Snapshot {
  readonly step: number;
  readonly params: Float64Array;
  readonly rng: RngState;
  readonly settings: Settings;
}

export interface Metrics {
  readonly step: number;
  readonly train: Evaluation;
  readonly valid: Evaluation;
  /** Weight gradient norm per layer over the whole training set, input side first. */
  readonly gradientNorms: number[];
}

const SNAPSHOT_EVERY = 100;

/**
 * One training run. Its state at any step depends only on (spec, seed, interventions),
 * so earlier steps are recovered by replaying from the nearest snapshot, and a branch
 * is the same run with one more intervention.
 */
export class Run {
  readonly spec: RunSpec;
  readonly seed: number;
  readonly interventions: readonly Intervention[];
  readonly data: { train: Dataset; valid: Dataset };
  readonly network: Network;
  private readonly snapshots: Snapshot[];
  private readonly gradient: Float64Array;
  private readonly batch: Int32Array;

  private step_: number;
  private params_: Float64Array;
  private rng: Rng;
  private settings_: Settings;

  constructor(spec: RunSpec, seed: number, interventions: readonly Intervention[] = [], source?: Run) {
    this.spec = spec;
    this.seed = seed;
    this.interventions = interventions;
    this.data = source?.data ?? makeData(spec.data, seed);
    this.network = new Network(spec.hidden);
    this.gradient = new Float64Array(this.network.parameterCount);
    this.batch = new Int32Array(spec.batchSize);

    this.step_ = 0;
    this.rng = Rng.fromSeed(seed, 4);
    this.settings_ = spec.settings;
    this.params_ = source
      ? new Float64Array(this.network.parameterCount)
      : this.network.initialize(spec.initGain, Rng.fromSeed(seed, 3));
    this.snapshots = source ? [...source.snapshots] : [this.snapshot()];
  }

  get step(): number { return this.step_; }
  get params(): Float64Array { return this.params_; }
  get settings(): Settings { return this.settings_; }

  /** Move to `target`, forwards by training or backwards by replaying. */
  seek(target: number): this {
    if (!Number.isInteger(target) || target < 0) throw new RangeError(`invalid step ${target}`);
    const nearest = this.snapshots[Math.min(Math.floor(target / SNAPSHOT_EVERY), this.snapshots.length - 1)];
    if (target < this.step_ || nearest.step > this.step_) this.restore(nearest);
    while (this.step_ < target) this.update();
    this.applyInterventions();
    return this;
  }

  /** A new run that shares this one's past and differs from `step` on. This run is unaffected. */
  branch(step: number, change: Partial<Settings>): Run {
    const kept = this.interventions.filter((i) => i.step <= step);
    const branch = new Run(this.spec, this.seed, [...kept, { step, change }], this);
    // Snapshots are taken before that step's interventions, so the one at `step` is still shared.
    branch.snapshots.length = Math.min(branch.snapshots.length, Math.floor(step / SNAPSHOT_EVERY) + 1);
    branch.restore(branch.snapshots[branch.snapshots.length - 1]);
    return branch.seek(step);
  }

  /** Depends only on the current state, so a replayed step reports the same numbers. */
  measure(): Metrics {
    const { network, params_: params, data } = this;
    const { activation } = this.settings_;
    network.backward(params, activation, data.train, this.gradient);
    return {
      step: this.step_,
      train: network.evaluate(params, activation, data.train),
      valid: network.evaluate(params, activation, data.valid),
      gradientNorms: network.layerNorms(this.gradient),
    };
  }

  /** Logits on a size x size grid over [-extent, extent]^2, top row first. */
  boundary(size: number, extent: number): Float32Array {
    const grid = new Float32Array(size * size);
    const at = (i: number) => ((2 * (i + 0.5)) / size - 1) * extent;
    for (let row = 0; row < size; row++) {
      for (let col = 0; col < size; col++) {
        grid[row * size + col] =
          this.network.forward(this.params_, this.settings_.activation, at(col), -at(row));
      }
    }
    return grid;
  }

  private update(): void {
    this.applyInterventions();
    const { batch, gradient, params_: params } = this;
    const { learningRate, weightDecay, activation } = this.settings_;
    for (let i = 0; i < batch.length; i++) batch[i] = this.rng.integer(this.data.train.y.length);
    this.network.backward(params, activation, this.data.train, gradient, weightDecay, batch);
    for (let i = 0; i < params.length; i++) params[i] -= learningRate * gradient[i];
    this.step_++;
    if (this.step_ === this.snapshots.length * SNAPSHOT_EVERY) this.snapshots.push(this.snapshot());
  }

  /** Setting a value twice is harmless, so this may run more than once at the same step. */
  private applyInterventions(): void {
    for (const { step, change } of this.interventions) {
      if (step === this.step_) this.settings_ = { ...this.settings_, ...change };
    }
  }

  private snapshot(): Snapshot {
    return { step: this.step_, params: this.params_.slice(), rng: this.rng.state, settings: this.settings_ };
  }

  private restore(snapshot: Snapshot): void {
    this.step_ = snapshot.step;
    this.params_ = snapshot.params.slice();
    this.rng = new Rng(snapshot.rng);
    this.settings_ = snapshot.settings;
  }
}
