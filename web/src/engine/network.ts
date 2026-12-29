import type { Dataset } from "./data.ts";
import { exp, log1p, sigmoid } from "./math.ts";
import type { Rng } from "./rng.ts";

export type Activation = "relu" | "sigmoid" | "tanh";

/** Index ranges of one layer's weights (outputs x inputs) and biases in the flat parameter array. */
interface Layer {
  readonly inputs: number;
  readonly outputs: number;
  readonly weights: number;
  readonly biases: number;
}

function activate(kind: Activation, z: number): number {
  if (kind === "relu") return z > 0 ? z : 0;
  const s = sigmoid(kind === "tanh" ? 2 * z : z);
  return kind === "tanh" ? 2 * s - 1 : s;
}

/** Slope of the activation, from its output. */
function slope(kind: Activation, a: number): number {
  if (kind === "relu") return a > 0 ? 1 : 0;
  return kind === "tanh" ? 1 - a * a : a * (1 - a);
}

/** A neuron responds to a sample when its slope exceeds this; otherwise it passes back almost no gradient. */
const RESPONSIVE_SLOPE = 0.01;

export interface Evaluation {
  readonly loss: number;
  readonly accuracy: number;
  /** Per hidden layer and neuron, the share of samples the neuron responds to. 0 means dead. */
  readonly responsive: Float64Array[];
}

/** Fully connected binary classifier: two inputs, hidden layers, one logit. */
export class Network {
  readonly layers: readonly Layer[];
  readonly parameterCount: number;
  private readonly outputs: Float64Array[];
  private readonly deltas: Float64Array[];

  constructor(hidden: readonly number[]) {
    const sizes = [2, ...hidden, 1];
    let offset = 0;
    this.layers = hidden.concat(1).map((outputs, i) => {
      const inputs = sizes[i];
      const layer = { inputs, outputs, weights: offset, biases: offset + inputs * outputs };
      offset += (inputs + 1) * outputs;
      return layer;
    });
    this.parameterCount = offset;
    this.outputs = sizes.map((size) => new Float64Array(size));
    this.deltas = sizes.slice(1).map((size) => new Float64Array(size));
  }

  /** Weights ~ N(0, gain^2 / inputs), biases 0. */
  initialize(gain: number, rng: Rng): Float64Array {
    const params = new Float64Array(this.parameterCount);
    for (const { inputs, weights, biases } of this.layers) {
      const scale = gain / Math.sqrt(inputs);
      for (let i = weights; i < biases; i++) params[i] = scale * rng.normal();
    }
    return params;
  }

  /** Logit for one point. Positive means class 1. */
  forward(params: Float64Array, activation: Activation, x0: number, x1: number): number {
    const { layers, outputs } = this;
    outputs[0][0] = x0;
    outputs[0][1] = x1;
    for (let l = 0; l < layers.length; l++) {
      const { inputs, outputs: count, weights, biases } = layers[l];
      const input = outputs[l];
      const output = outputs[l + 1];
      for (let j = 0; j < count; j++) {
        let z = params[biases + j];
        const row = weights + j * inputs;
        for (let i = 0; i < inputs; i++) z += params[row + i] * input[i];
        output[j] = l === layers.length - 1 ? z : activate(activation, z);
      }
    }
    return outputs[layers.length][0];
  }

  /**
   * Mean loss over the samples in `indices` (all when omitted). Writes the gradient of
   * mean loss + weightDecay / 2 * |weights|^2 into `gradient`; the returned loss excludes the penalty.
   */
  backward(
    params: Float64Array, activation: Activation, data: Dataset, gradient: Float64Array,
    weightDecay = 0, indices?: Int32Array,
  ): number {
    const { layers, outputs, deltas } = this;
    const count = indices ? indices.length : data.y.length;
    const last = layers.length - 1;
    let loss = 0;
    gradient.fill(0);
    for (let n = 0; n < count; n++) {
      const index = indices ? indices[n] : n;
      const z = this.forward(params, activation, data.x[2 * index], data.x[2 * index + 1]);
      loss += logitLoss(z, data.y[index]);
      deltas[last][0] = (sigmoid(z) - data.y[index]) / count;
      for (let l = last; l >= 0; l--) {
        const { inputs, outputs: size, weights, biases } = layers[l];
        const input = outputs[l];
        const delta = deltas[l];
        const previous = l > 0 ? deltas[l - 1] : null;
        previous?.fill(0);
        for (let j = 0; j < size; j++) {
          const d = delta[j];
          if (d === 0) continue;
          const row = weights + j * inputs;
          gradient[biases + j] += d;
          for (let i = 0; i < inputs; i++) {
            gradient[row + i] += d * input[i];
            if (previous) previous[i] += d * params[row + i];
          }
        }
        if (previous) for (let i = 0; i < inputs; i++) previous[i] *= slope(activation, input[i]);
      }
    }
    if (weightDecay > 0) {
      for (const { weights, biases } of layers) {
        for (let i = weights; i < biases; i++) gradient[i] += weightDecay * params[i];
      }
    }
    return loss / count;
  }

  evaluate(params: Float64Array, activation: Activation, data: Dataset): Evaluation {
    const responsive = this.layers.slice(0, -1).map((layer) => new Float64Array(layer.outputs));
    const count = data.y.length;
    let loss = 0;
    let correct = 0;
    for (let n = 0; n < count; n++) {
      const z = this.forward(params, activation, data.x[2 * n], data.x[2 * n + 1]);
      loss += logitLoss(z, data.y[n]);
      if (z > 0 === (data.y[n] === 1)) correct++;
      for (let l = 0; l < responsive.length; l++) {
        const output = this.outputs[l + 1];
        for (let j = 0; j < output.length; j++) {
          if (slope(activation, output[j]) > RESPONSIVE_SLOPE) responsive[l][j] += 1 / count;
        }
      }
    }
    return { loss: loss / count, accuracy: correct / count, responsive };
  }

  /** Logits on a size x size grid over [-extent, extent]^2, top row first. */
  grid(params: Float64Array, activation: Activation, size: number, extent: number): Float32Array {
    const logits = new Float32Array(size * size);
    const at = (i: number) => ((2 * (i + 0.5)) / size - 1) * extent;
    for (let row = 0; row < size; row++) {
      for (let col = 0; col < size; col++) {
        logits[row * size + col] = this.forward(params, activation, at(col), -at(row));
      }
    }
    return logits;
  }

  /** L2 norm of each layer's weight gradient. */
  layerNorms(gradient: Float64Array): number[] {
    return this.layers.map(({ weights, biases }) => {
      let sum = 0;
      for (let i = weights; i < biases; i++) sum += gradient[i] * gradient[i];
      return Math.sqrt(sum);
    });
  }
}

/** Binary cross-entropy from the logit, without overflow. */
function logitLoss(z: number, y: number): number {
  return (z > 0 ? z : 0) - z * y + log1p(exp(z > 0 ? -z : z));
}
