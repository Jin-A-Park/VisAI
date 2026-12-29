import type { Command, Report } from "../worker/session.ts";
import { lesson } from "./lesson.ts";
import { Player } from "./player.ts";
import { Records, type Summary, summarize } from "./records.ts";
import { type Action, type Attempt, initialState, reduce } from "./state.ts";
import { type Series, Timeline, type TimelineOptions } from "./timeline.ts";

const PLAYBACK_MS = 18_000; // for the whole time axis
const NEGLECT = "neglect";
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

type Key = "loss" | "gradient" | "dead";
type Format = (value: number) => string;
interface Chart { key: Key; timeline: Timeline; readout: HTMLElement; format: Format }

function addChart(key: Key, title: string, hint: string, format: Format, options: Omit<TimelineOptions, "label" | "totalSteps">): Chart {
  const readout = h("span", { className: "readout" });
  const host = h("div");
  const caption = h("figcaption", {}, h("h3", { textContent: title }), readout, h("span", { className: "hint", textContent: hint }));
  $("#chart-list").append(h("figure", {}, caption, host));
  return { key, readout, format, timeline: new Timeline(host, { ...options, label: title, totalSteps }, moveCursor) };
}

const charts: Chart[] = [
  addChart("loss", "훈련 손실", "낮을수록 훈련 데이터를 잘 맞힙니다. 1보다 큰 값은 위 끝에 붙여 그렸습니다.",
    (v) => (v >= 0.01 ? v.toFixed(2) : v.toFixed(3)),
    { domain: [0, 1], yTicks: [0, 0.5, 1], height: 220, gap: true }),
  addChart("gradient", "첫 층 기울기 크기", "0에 가까우면 첫 층이 거의 배우지 못합니다. 눈금 하나마다 10배입니다.",
    (v) => (v === 0 ? "0" : v < 0.0001 ? "0.0001 미만" : String(Number(v.toPrecision(2)))),
    { domain: [1e-4, 10], yTicks: [1e-4, 1e-3, 1e-2, 0.1, 1, 10], log: true, height: 150 }),
  addChart("dead", "죽은 뉴런 수", `모든 훈련 데이터에 반응하지 않는 뉴런입니다. 전체는 ${lesson.hiddenNeurons}개입니다.`, String,
    { domain: [0, 64], yTicks: [0, 32, 64], height: 130 }),
];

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
  for (const { key, timeline, readout, format } of charts) {
    const series: Series[] = current
      ? [
        { role: "shared", label: "", points: records.points(NEGLECT, key, 0, current.step) },
        { role: "neglect", label: "방치", points: records.points(NEGLECT, key, current.step, revealed) },
        { role: "treated", label: "처방", points: records.points(current.run, key, current.step, revealed) },
      ]
      : [{ role: "shared", label: "", points: records.points(NEGLECT, key, 0, revealed) }];
    timeline.update({ series, cursor, branch: current?.step });

    const value = (run: string) => {
      const record = records.at(run, cursor);
      return record ? format(record[key]) : "";
    };
    const key_ = (role: string) => h("span", { className: `key ${role}` });
    readout.replaceChildren(...(current && cursor >= current.step
      ? [key_("treated"), `처방 `, h("strong", { textContent: value(current.run) }), key_("neglect"), `방치 `, h("strong", { textContent: value(NEGLECT) })]
      : [h("strong", { textContent: value(NEGLECT) })]));
  }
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

function renderTable(): void {
  const current = attempt();
  const runs: [string, string][] = current ? [[current.run, "처방"], [NEGLECT, "방치"]] : [[NEGLECT, ""]];
  const steps = records.get(NEGLECT).map((r) => r.step).filter((s) => s <= revealed && (s <= 300 ? s % 20 === 0 : s % 200 === 0));
  const cell = (record: Summary | undefined, chart: Chart) =>
    h("td", { textContent: record ? chart.format(record[chart.key]) : "" });
  const titles = { loss: "손실", gradient: "기울기", dead: "죽은 뉴런" };
  $("#table").replaceChildren(
    h("thead", {}, h("tr", {}, h("th", { textContent: "스텝" }),
      ...charts.flatMap((c) => runs.map(([, name]) => h("th", { textContent: `${titles[c.key]} ${name}`.trim() }))))),
    h("tbody", {}, ...steps.map((step) => h("tr", {}, h("td", { textContent: step.toLocaleString("ko") }),
      ...charts.flatMap((c) => runs.map(([run]) =>
        cell(run !== NEGLECT && current && step < current.step ? undefined : records.at(run, step), c)))))),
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
    text(`개입한 순간 죽은 뉴런은 ${lesson.hiddenNeurons}개 중 ${atBranch.dead}개였습니다.`),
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
