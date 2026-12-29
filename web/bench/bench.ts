import * as tf from "@tensorflow/tfjs";
import { EXPECTED_FINGERPRINT, fingerprint } from "../src/engine/fingerprint.ts";
import { Run } from "../src/engine/run.ts";
import { scenarios } from "../src/scenarios/index.ts";
import type { Command, Report } from "../src/worker/session.ts";

const { spec } = scenarios[0];
const results: Record<string, string> = {};
function show(name: string, value: string): void {
  results[name] = value;
  document.querySelector<HTMLTableElement>("#results")!.insertAdjacentHTML("beforeend", `<tr><td>${name}<td>${value}`);
}
const median = (values: number[]) => values.sort((a, b) => a - b)[values.length >> 1];
const pause = () => new Promise((resolve) => setTimeout(resolve, 50));

/** Milliseconds per training step on the main thread, without recording any metrics. */
function ownEngine(): number {
  new Run(spec, 1).seek(500); // warm up the JIT
  return median([1, 2, 3].map((seed) => {
    const run = new Run(spec, seed);
    const start = performance.now();
    run.seek(1000);
    return (performance.now() - start) / 1000;
  }));
}

/** The same network, data, batch size and optimizer in TensorFlow.js. */
async function tensorflow(backend: string): Promise<number> {
  if (!(await tf.setBackend(backend))) throw new Error(`${backend} unavailable`);
  await tf.ready();
  const { x, y } = new Run(spec, 1).data.train;
  const sizes = [2, ...spec.hidden, 1];
  const layers = sizes.slice(1).map((size, i) => ({
    w: tf.variable(tf.randomNormal([sizes[i], size], 0, spec.initGain / Math.sqrt(sizes[i]))),
    b: tf.variable(tf.zeros([size])),
  }));
  const optimizer = tf.train.sgd(0.1);
  const step = () => tf.tidy(() => {
    const picks = Array.from({ length: spec.batchSize }, () => Math.floor(Math.random() * y.length));
    const input = tf.tensor2d(picks.flatMap((i) => [x[2 * i], x[2 * i + 1]]), [picks.length, 2]);
    const labels = tf.tensor2d(picks.map((i) => y[i]), [picks.length, 1]);
    optimizer.minimize(() => {
      let h: tf.Tensor = input;
      layers.forEach(({ w, b }, i) => {
        h = h.matMul(w).add(b);
        if (i < layers.length - 1) h = h.relu();
      });
      return tf.losses.sigmoidCrossEntropy(labels, h) as tf.Scalar;
    });
  });
  const measure = async (steps: number) => {
    const start = performance.now();
    for (let i = 0; i < steps; i++) step();
    await layers[0].w.data(); // wait for queued GPU work
    return (performance.now() - start) / steps;
  };
  await measure(100);
  const times: number[] = [];
  for (let i = 0; i < 3; i++) times.push(await measure(300));
  return median(times);
}

/** The real workload: two runs with metrics in the worker, while commands keep arriving. */
function worker(): Promise<{ total: number; latency: number; worst: number }> {
  return new Promise((resolve, reject) => {
    const w = new Worker(new URL("../src/worker/worker.ts", import.meta.url), { type: "module" });
    const send = (command: Command) => w.postMessage(command);
    const waits: number[] = [];
    let start = 0;
    let asked = 0;
    let timer = 0;
    w.onerror = (event) => reject(new Error(event.message));
    w.onmessage = ({ data }: MessageEvent<Report>) => {
      if (data.type === "error") reject(new Error(data.message));
      if (data.type === "metrics" && data.run === "mine" && !start) {
        start = performance.now();
        send({ type: "advance", to: scenarios[0].totalSteps });
        timer = window.setInterval(() => {
          if (asked) return;
          asked = performance.now();
          send({ type: "inspect", run: "mine", step: 0, gridSize: 40 });
        }, 50);
      }
      if (data.type === "inspection") { waits.push(performance.now() - asked); asked = 0; }
      if (data.type === "stopped") {
        clearInterval(timer);
        w.terminate();
        const worst = Math.max(...waits);
        resolve({ total: performance.now() - start, latency: median(waits), worst });
      }
    };
    send({ type: "open", scenario: scenarios[0].id, seed: 1 });
    send({ type: "branch", from: "neglect", id: "mine", step: 0, change: { learningRate: 0.1 } });
  });
}

const ms = (value: number, digits = 1) => `${value.toFixed(digits)} ms`;
try {
  await pause();
  const print = fingerprint();
  show("재현 지문", print === EXPECTED_FINGERPRINT ? `${print} (일치)` : `${print} (불일치!)`);
  await pause();
  const own = ownEngine();
  show("자체 엔진, 1스텝", ms(own, 3));
  await pause();
  const { total, latency, worst } = await worker();
  show(`Worker에서 두 학습 ${scenarios[0].totalSteps}스텝 + 지표`, ms(total, 0));
  show("학습 중 명령 응답, 중앙값", ms(latency));
  show("학습 중 명령 응답, 최대", ms(worst));
  for (const backend of ["cpu", "webgl"]) {
    await pause();
    try {
      const time = await tensorflow(backend);
      show(`TensorFlow.js ${backend}, 1스텝`, `${ms(time, 3)} (${(time / own).toFixed(0)}배)`);
    } catch (error) {
      show(`TensorFlow.js ${backend}`, `실행 불가: ${error}`);
    }
  }
  document.querySelector("#status")!.textContent = "측정이 끝났습니다.";
} catch (error) {
  document.querySelector("#status")!.textContent = `실패: ${error}`;
}
document.title = "done";
Object.assign(window, { results });
