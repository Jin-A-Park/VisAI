import { makeData } from "../engine/data.ts";
import { scenarios } from "../scenarios/index.ts";
import { type Command, GRID_EXTENT, type Report } from "../worker/session.ts";
import { Boundary } from "./boundary.ts";
import { lesson } from "./lesson.ts";
import { Player } from "./player.ts";
import { deathPalette, gradientPalette } from "./palettes.ts";
import { Records, type Summary, deathOrder, summarize } from "./records.ts";
import { type Action, type Attempt, initialState, reduce } from "./state.ts";
import { type Column, StepMap, type StepMapOptions } from "./step-map.ts";
import { type Series, Timeline } from "./timeline.ts";

const PLAYBACK_MS = 18_000; // for the whole time axis
const NEGLECT = "neglect";
const GRID_SIZE = 48;
const { totalSteps, observeUntil } = lesson;

const $ = <T extends HTMLElement>(selector: string) => document.querySelector<T>(selector)!;

function h<K extends keyof HTMLElementTagNameMap>(
  tag: K, properties: Partial<HTMLElementTagNameMap[K]> = {}, ...children: (Node | string)[]
): HTMLElementTagNameMap[K] {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children);
  return node;
}

const percent = (value: number) => `${Math.round(value * 100)}%`;

let state = initialState;
const records = new Records();
const worker = new Worker(new URL("../worker/worker.ts", import.meta.url), { type: "module" });
const send = (command: Command) => worker.postMessage(command);
const attempt = (): Attempt | undefined => (state.phase === "compare" ? state.attempts.at(-1) : undefined);
const available = () => {
  const current = attempt();
  return Math.min(records.reached(NEGLECT), current ? records.reached(current.run) : Infinity);
};

/** Last step the learner may look at. It never goes back within a phase. */
let revealed = 0;
let cursor = 0;
const player = new Player(() => {
  revealed = Math.max(revealed, player.step);
  cursor = player.step;
  if (player.finished) {
    if (state.phase === "observe") return dispatch({ type: "observed" });
    if (state.phase === "compare") renderTask();
  }
  renderCharts();
});

// ---- charts

const { spec } = scenarios.find((s) => s.id === lesson.scenario)!;
const neuronCount = spec.hidden.reduce((a, b) => a + b, 0);
const layerNames = [...spec.hidden.map((_, i) => `${i + 1}층`), "출력"];
const formatLoss = (v: number) => (v >= 0.01 ? v.toFixed(2) : v.toFixed(3));
const formatGradient = (v: number) => (v === 0 ? "0" : v < 0.0001 ? "0.0001 미만" : String(Number(v.toPrecision(2))));

/** What the charts show: one run until the learner intervenes, then two. */
interface Lane { readonly run: string; readonly name: string; readonly role: "treated" | "neglect" | "shared" }
function lanes(): Lane[] {
  const current = attempt();
  return current
    ? [{ run: current.run, name: "처방", role: "treated" }, { run: NEGLECT, name: "방치", role: "neglect" }]
    : [{ run: NEGLECT, name: "", role: "shared" }];
}
/** A branch has no records of its own before it split off, so its past is the neglected run's. */
function recordAt(run: string, step: number): Summary | undefined {
  const current = attempt();
  return records.at(current && step < current.step ? NEGLECT : run, step);
}

function figure(title: string, hint: string, ...content: Node[]): HTMLElement {
  const readout = h("span", { className: "readout" });
  $("#chart-list").append(h("figure", {},
    h("figcaption", {}, h("h3", { textContent: title }), readout, h("span", { className: "hint", textContent: hint })), ...content));
  return readout;
}
function showReadout(node: HTMLElement, format: (record: Summary) => string): void {
  node.replaceChildren(...lanes().flatMap(({ run, name, role }) => {
    const record = recordAt(run, cursor);
    const value = h("strong", { textContent: record ? format(record) : "" });
    return role === "shared" ? [value] : [h("span", { className: `key ${role}` }), `${name} `, value];
  }));
}

const lossHost = h("div");
const lossReadout = figure("훈련 손실", "낮을수록 훈련 데이터를 잘 맞힙니다. 1보다 큰 값은 위 끝에 붙여 그렸습니다.", lossHost);
const lossChart = new Timeline(lossHost,
  { label: "훈련 손실", totalSteps, domain: [0, 1], yTicks: [0, 0.5, 1], height: 220, gap: true }, moveCursor);

const trainingData = makeData(spec.data, lesson.seed).train;
const boundaryPanels = [0, 1].map(() => {
  const name = h("span", { className: "panel-name" });
  const host = h("div", { className: "panel" }, name);
  return { host, name, chart: new Boundary(host, "결정 경계", trainingData, GRID_EXTENT) };
});
const boundaryReadout = figure("결정 경계",
  "신경망이 각 자리를 동그라미와 세모 중 어느 쪽으로 보는지 칠했습니다. 옅을수록 망설이고, 검은 선에서 판단이 바뀝니다.",
  h("div", { className: "panels" }, ...boundaryPanels.map((p) => p.host)));

/** One map per lane. The lower one is hidden until there are two runs. */
function mapPair(options: Omit<StepMapOptions, "ticks" | "totalSteps">) {
  const hosts = [h("div"), h("div")];
  // The upper map needs step numbers only while it is alone, which is fixed at construction, so there are two of it.
  const alone = h("div");
  const single = new StepMap(alone, { ...options, totalSteps }, moveCursor);
  const pair = hosts.map((host, i) => new StepMap(host, { ...options, totalSteps, ticks: i === 1 }, moveCursor));
  return {
    nodes: [alone, ...hosts],
    update(key: string, values: (record: Summary) => ArrayLike<number>): void {
      const current = attempt();
      const shown = lanes();
      alone.hidden = shown.length === 2;
      for (const host of hosts) host.hidden = shown.length === 1;
      shown.forEach(({ run, name }, i) => {
        const columns = columnsFor(run, key, values);
        (shown.length === 1 ? single : pair[i]).update({ id: `${run} ${key}`, columns, until: revealed, cursor, branch: current?.step, name });
      });
    },
  };
}
const columnCache = new Map<string, { size: number; columns: Column[] }>();
function columnsFor(run: string, key: string, values: (record: Summary) => ArrayLike<number>): Column[] {
  const current = attempt();
  const own = records.get(run);
  const past = current && run !== NEGLECT ? records.get(NEGLECT).filter((r) => r.step < current.step) : [];
  const size = past.length + own.length;
  const cached = columnCache.get(`${run} ${key}`);
  if (cached?.size === size) return cached.columns;
  const columns = [...past, ...own].map((record) => ({ step: record.step, values: values(record) }));
  columnCache.set(`${run} ${key}`, { size, columns });
  return columns;
}

const gradientMaps = mapPair({
  label: "층별 기울기", rowHeight: 20, palette: gradientPalette, groups: layerNames.map((label) => ({ label, rows: 1 })),
});
const gradientReadout = figure("층별 기울기", "기울기가 0에 가까운 층은 거의 배우지 못합니다.",
  h("p", { className: "legend" }, "0.0001 이하 ", h("span", { className: "ramp" }), " 1 이상"), ...gradientMaps.nodes);

const neuronMaps = mapPair({
  label: "뉴런 지도", rowHeight: 2, palette: deathPalette, groups: spec.hidden.map((rows, i) => ({ label: `${i + 1}층`, rows })),
});
const neuronHint = h("span");
const neuronReadout = figure("뉴런 지도", `가로줄 하나가 뉴런 하나이고, 전체는 ${neuronCount}개입니다.`,
  h("p", { className: "legend" }, h("span", { className: "swatch alive" }), "반응함 ",
    h("span", { className: "swatch dead" }), "죽음: 어떤 훈련 데이터에도 반응하지 않음 ", neuronHint), ...neuronMaps.nodes);
let neuronOrder: number[] | undefined;

function moveCursor(step: number): void {
  player.pause();
  cursor = Math.max(0, Math.min(Math.round(step), revealed));
  // Settle on a recorded step, so that the numbers and the branch point are exact.
  cursor = records.at(NEGLECT, cursor)?.step ?? 0;
  renderCharts();
  if (state.phase === "intervene") updateInterventionStep();
}

function renderCharts(): void {
  const current = attempt();
  const series: Series[] = current
    ? [
      { role: "shared", label: "", points: records.points(NEGLECT, "loss", 0, current.step) },
      { role: "neglect", label: "방치", points: records.points(NEGLECT, "loss", current.step, revealed) },
      { role: "treated", label: "처방", points: records.points(current.run, "loss", current.step, revealed) },
    ]
    : [{ role: "shared", label: "", points: records.points(NEGLECT, "loss", 0, revealed) }];
  lossChart.update({ series, cursor, branch: current?.step });
  showReadout(lossReadout, (r) => formatLoss(r.loss));

  showReadout(boundaryReadout, (r) => `정확도 ${percent(r.accuracy)}`);
  renderBoundaries();

  gradientMaps.update("gradients", (r) => r.gradients);
  showReadout(gradientReadout, (r) => `1층 ${formatGradient(r.gradients[0])}`);

  // Sorting needs the whole record, so it starts once the observation is over and then stays fixed.
  if (!neuronOrder && state.phase !== "observe") {
    neuronOrder = deathOrder(records.get(NEGLECT).filter((r) => r.step <= observeUntil), spec.hidden);
    neuronHint.textContent = "(층마다 오래 죽어 있던 뉴런을 위로 정렬)";
  }
  const order = neuronOrder;
  neuronMaps.update(order ? "sorted" : "neurons", (r) => (order ? order.map((n) => r.neurons[n]) : r.neurons));
  showReadout(neuronReadout, (r) => `${r.dead}개 죽음`);

  const slider = $<HTMLInputElement>("#step");
  // The slider follows the same square-root axis as the charts.
  slider.max = "1000";
  slider.value = String(Math.round(1000 * Math.sqrt(cursor / totalSteps)));
  slider.setAttribute("aria-valuetext", `${cursor}스텝`);
  $("#step-value").textContent = cursor.toLocaleString("ko");
  const play = $<HTMLButtonElement>("#play");
  play.textContent = player.playing ? "멈춤" : "재생";
  play.disabled = !player.playing && revealed >= goal();
  if (!player.playing && $<HTMLDetailsElement>("details").open) renderTable();
}

// Grids come from the worker, one request at a time. Steps passed over in the meantime are skipped.
const grids = new Map<string, Float32Array>();
let requested = "";
function renderBoundaries(): void {
  const current = attempt();
  const shown = lanes();
  boundaryPanels.forEach((panel, i) => {
    const lane = shown[i];
    panel.host.hidden = !lane;
    if (!lane) return;
    panel.name.replaceChildren(...(lane.name ? [h("span", { className: `key ${lane.role}` }), lane.name] : []));
    const run = current && cursor < current.step ? NEGLECT : lane.run;
    const step = records.at(run, cursor)?.step;
    if (step === undefined) return;
    const key = `${run} ${step}`;
    const grid = grids.get(key);
    if (grid) panel.chart.update(grid);
    else if (!requested) {
      requested = key;
      send({ type: "inspect", run, step, gridSize: GRID_SIZE });
    }
  });
}

function renderTable(): void {
  const shown = lanes();
  const current = attempt();
  const steps = records.get(NEGLECT).map((r) => r.step).filter((s) => s <= revealed && (s <= 300 ? s % 20 === 0 : s % 200 === 0));
  const measures: [string, (r: Summary) => string][] = [
    ["손실", (r) => formatLoss(r.loss)],
    ["정확도", (r) => percent(r.accuracy)],
    ...layerNames.map((name, i): [string, (r: Summary) => string] => [`${name} 기울기`, (r) => formatGradient(r.gradients[i])]),
    ["죽은 뉴런", (r) => String(r.dead)],
  ];
  $("#table").replaceChildren(
    h("thead", {}, h("tr", {}, h("th", { textContent: "스텝" }),
      ...measures.flatMap(([title]) => shown.map(({ name }) => h("th", { textContent: `${title} ${name}`.trim() }))))),
    h("tbody", {}, ...steps.map((step) => h("tr", {}, h("td", { textContent: step.toLocaleString("ko") }),
      ...measures.flatMap(([, format]) => shown.map(({ run }) => {
        const record = current && run !== NEGLECT && step < current.step ? undefined : records.at(run, step);
        return h("td", { textContent: record ? format(record) : "" });
      }))))),
  );
}

// ---- tasks

const goal = () => (state.phase === "compare" ? totalSteps : observeUntil);
const play = () => player.play(goal(), PLAYBACK_MS, totalSteps, available);

function dispatch(action: Action): void {
  state = reduce(state, action);
  player.pause();
  if (action.type === "intervened") {
    const { run, step } = state.attempts.at(-1)!;
    const { change } = lesson.remedies.find((r) => r.id === action.remedy)!;
    send({ type: "branch", from: NEGLECT, id: run, step, change });
    send({ type: "advance", to: totalSteps });
    revealed = cursor = player.step = step;
    play();
  }
  if (action.type === "retry") {
    revealed = observeUntil;
    cursor = state.attempts.at(-1)!.step;
  }
  renderTask();
  renderCharts();
}

function options(name: string, legend: string, choices: readonly { id: string; label: string }[]): HTMLFieldSetElement {
  return h("fieldset", {}, h("legend", { textContent: legend }), ...choices.map(({ id, label }) =>
    h("label", { className: "option" }, h("input", { type: "radio", name, value: id, required: true }), h("span", { textContent: label }))));
}

function form(submit: string, onSubmit: (data: FormData) => void, ...children: Node[]): HTMLFormElement {
  const node = h("form", {}, ...children, h("button", { className: "primary", textContent: submit }));
  node.addEventListener("submit", (event) => {
    event.preventDefault();
    onSubmit(new FormData(node));
  });
  return node;
}

function button(label: string, onClick: () => void, primary = false): HTMLButtonElement {
  const node = h("button", { type: "button", textContent: label, className: primary ? "primary" : "" });
  node.addEventListener("click", onClick);
  return node;
}

function updateInterventionStep(): void {
  const node = document.querySelector("#at-step");
  if (node) node.textContent = `${cursor.toLocaleString("ko")}스텝`;
}

function renderTask(): void {
  const task = $("#task");
  const heading = (text: string) => h("h2", { textContent: text });
  const text = (value: string) => h("p", { textContent: value });
  if (state.phase === "observe") {
    task.replaceChildren(heading("1. 관찰"), text("이 학습은 어딘가 잘못됐습니다. 그래프가 어떻게 변하는지 지켜보세요."),
      button("끝까지 바로 보기", () => { if (!player.playing) play(); player.skip(); }));
  } else if (state.phase === "diagnose") {
    task.replaceChildren(heading("2. 진단"), text("그래프나 막대를 움직이면 지난 스텝을 다시 볼 수 있습니다."),
      form("진단하기", (data) => dispatch({ type: "diagnosed", cause: String(data.get("cause")), evidence: String(data.get("evidence")) }),
        options("cause", "원인은 무엇일까요?", lesson.causes),
        options("evidence", "어느 그래프를 보고 판단했나요?", lesson.evidence)));
  } else if (state.phase === "intervene") {
    task.replaceChildren(heading("3. 개입"),
      text("시간을 되돌려 원하는 스텝에서 고칠 수 있습니다. 그래프나 막대로 시점을 고르세요."),
      form("여기서 고치기", (data) => dispatch({ type: "intervened", step: cursor, remedy: String(data.get("remedy")) }),
        h("p", {}, "개입 시점 ", h("strong", { id: "at-step" })),
        options("remedy", "무엇을 바꿀까요?", lesson.remedies)));
    updateInterventionStep();
  } else {
    renderComparison(task, heading, text);
  }
}

function renderComparison(task: HTMLElement, heading: (t: string) => HTMLElement, text: (t: string) => HTMLElement): void {
  const current = state.attempts.at(-1)!;
  if (!player.finished || player.playing) {
    task.replaceChildren(heading("4. 비교"),
      text(`${current.step.toLocaleString("ko")}스텝에서 학습이 둘로 갈라졌습니다. 하나는 고쳤고 하나는 그대로 뒀습니다.`),
      button("끝까지 바로 보기", () => { if (!player.playing) play(); player.skip(); }));
    return;
  }
  const last = (run: string) => records.at(run, totalSteps)!;
  const neglect = last(NEGLECT);
  const result = last(current.run);
  const atBranch = records.at(NEGLECT, current.step)!;
  const label = (list: readonly { id: string; label: string }[], id?: string) => list.find((c) => c.id === id)!.label;
  const correct = state.cause === lesson.correctCause;

  task.replaceChildren(
    heading("4. 결과"),
    h("p", {}, "처음 보는 데이터의 정확도는 처방한 쪽이 ", h("strong", { textContent: percent(result.accuracy) }),
      ", 방치한 쪽이 ", h("strong", { textContent: percent(neglect.accuracy) }), "입니다."),
    text(`개입한 순간 죽은 뉴런은 ${neuronCount}개 중 ${atBranch.dead}개였습니다.`),
    text(correct
      ? `진단은 맞았습니다. 원인은 "${label(lesson.causes, lesson.correctCause)}"입니다.`
      : `원인은 "${label(lesson.causes, lesson.correctCause)}"입니다. "${label(lesson.causes, state.cause)}"를 골랐습니다.`),
    h("table", { className: "attempts" },
      h("thead", {}, h("tr", {}, ...["스텝", "처방", "정확도"].map((t) => h("th", { textContent: t })))),
      h("tbody", {}, ...state.attempts.map((a) => h("tr", {},
        h("td", { textContent: a.step.toLocaleString("ko") }),
        h("td", { textContent: label(lesson.remedies, a.remedy) }),
        h("td", { textContent: percent(last(a.run).accuracy) }))))),
    text("같은 처방을 더 이르게, 또는 더 늦게 해 보면 결과가 달라질까요?"),
    button("다시 개입하기", () => dispatch({ type: "retry" }), true),
  );
}

// ---- wiring

worker.onmessage = ({ data }: MessageEvent<Report>) => {
  if (data.type === "metrics") records.add(data.run, summarize(data.metrics));
  if (data.type === "inspection") {
    grids.set(requested, data.grid);
    requested = "";
    renderBoundaries();
  }
  if (data.type === "error") fail(data.message);
};
worker.onerror = (event) => fail(event.message);

function fail(message: string): void {
  player.pause();
  $("#task").replaceChildren(h("h2", { textContent: "학습을 이어갈 수 없습니다" }),
    h("p", { textContent: `페이지를 새로 고치면 처음부터 다시 할 수 있습니다. (${message})` }));
}

$("#play").addEventListener("click", () => {
  if (player.playing) {
    player.pause();
    renderCharts();
  } else {
    player.step = revealed;
    play();
    renderCharts();
  }
});
$<HTMLInputElement>("#step").addEventListener("input", (event) => {
  const share = Number((event.target as HTMLInputElement).value) / 1000;
  moveCursor(share * share * totalSteps);
});
$("details").addEventListener("toggle", renderCharts);

send({ type: "open", scenario: lesson.scenario, seed: lesson.seed });
send({ type: "advance", to: observeUntil });
renderTask();
play();
