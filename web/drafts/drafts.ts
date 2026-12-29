import { Run } from "../src/engine/run.ts";
import { Boundary, type BoundaryStyle } from "../src/lab/boundary.ts";
import { deathPalette, gradientPalette, neuronPalette } from "../src/lab/palettes.ts";
import { type Column, StepMap, type StepMapOptions } from "../src/lab/step-map.ts";
import { type Point, type Series, Timeline, type TimelineOptions } from "../src/lab/timeline.ts";
import { scenarios } from "../src/scenarios/index.ts";

const BRANCH = 80;
const steps = [...Array.from({ length: 60 }, (_, i) => i * 5), ...Array.from({ length: 186 }, (_, i) => 300 + i * 20)];
const run = new Run(scenarios[0].spec, 203);
const loss = (r: Run, from = 0): Point[] =>
  steps.filter((s) => s >= from).map((step) => ({ step, value: r.seek(step).measure().train.loss }));
const all = loss(run);
const treated = loss(run.branch(BRANCH, { learningRate: 0.1 }), BRANCH);
const neglect = all.filter((p) => p.step >= BRANCH);
const shared: Series = { role: "shared", label: "", points: all.filter((p) => p.step <= BRANCH) };
const both: Series[] = [shared, { role: "neglect", label: "방치", points: neglect }, { role: "treated", label: "처방", points: treated }];

const base: TimelineOptions = {
  label: "훈련 손실", totalSteps: 4000, domain: [0, 1], yTicks: [0, 0.5, 1],
};
function draft(title: string, note: string, charts: [TimelineOptions, Series[]][]): void {
  const section = document.createElement("section");
  const heading = document.createElement("h2");
  const text = document.createElement("p");
  heading.textContent = title;
  text.textContent = note;
  section.append(heading, text);
  document.querySelector("#drafts")!.append(section);
  for (const [options, series] of charts) {
    const host = document.createElement("div");
    section.append(host);
    new Timeline(host, options).update({ series, branch: BRANCH });
  }
}
draft("가. 균등 축, 두 선과 벌어진 폭", "스텝 간격이 일정하다.", [[{ ...base, time: "even", gap: true }, both]]);
draft("나. 초반 확대 축, 두 선과 벌어진 폭", "제곱근 축이라 초반 스텝이 넓게 보인다.", [[{ ...base, gap: true }, both]]);
draft("다. 위아래로 나눈 화면", "초반 확대 축에서 방치와 처방을 따로 그린다.",
  [[{ ...base, height: 120 }, [shared, both[1]]], [{ ...base, height: 120 }, [shared, both[2]]]]);
const other = new Map(neglect.map((p) => [p.step, p.value]));
draft("라. 차이만 표시", "방치 손실에서 처방 손실을 뺀 값. 0보다 크면 처방이 낫다.", [[
  { ...base, domain: [-0.5, 1], yTicks: [-0.5, 0, 0.5, 1] },
  [{ role: "treated", label: "차이", points: treated.map((p) => ({ step: p.step, value: other.get(p.step)! - p.value })) }],
]]);

// ---- helpers for the other charts

function section(title: string, note: string): HTMLElement {
  const node = document.createElement("section");
  const heading = document.createElement("h2");
  const text = document.createElement("p");
  heading.textContent = title;
  text.textContent = note;
  node.append(heading, text);
  document.querySelector("#drafts")!.append(node);
  return node;
}
const title = (text: string) => {
  const node = document.createElement("h1");
  node.textContent = text;
  document.querySelector("#drafts")!.append(node);
};
const host = (parent: HTMLElement) => parent.appendChild(document.createElement("div"));
const cured = run.branch(BRANCH, { learningRate: 0.1 });
const columns = (r: Run, values: (r: Run) => ArrayLike<number>): Column[] =>
  steps.map((step) => ({ step, values: values(r.seek(step)) }));
const view = { until: 4000, branch: BRANCH };

// ---- gradients: in which layer did the trouble start?

title("층별 기울기 초안");
const norms = { cured: columns(cured, (r) => r.measure().gradientNorms), run: columns(run, (r) => r.measure().gradientNorms) };
const layers = ["1층", "2층", "출력"];
const linesPart = section("가. 층마다 선 그래프", "로그 축. 층 세 개를 위아래로 놓는다.");
layers.forEach((name, i) => {
  const points = (c: Column[], from: number, to: number) =>
    c.filter((v) => v.step >= from && v.step <= to).map((v) => ({ step: v.step, value: v.values[i] }));
  new Timeline(host(linesPart), { ...base, label: name, height: 100, log: true, domain: [1e-4, 1], yTicks: [1e-4, 1e-2, 1] })
    .update({ branch: BRANCH, series: [
      { role: "shared", label: "", points: points(norms.run, 0, BRANCH) },
      { role: "neglect", label: "방치", points: points(norms.run, BRANCH, 4000) },
      { role: "treated", label: "처방", points: points(norms.cured, BRANCH, 4000) }] });
});
const heat = { label: "층별 기울기", totalSteps: 4000, palette: gradientPalette };
const lanes = section("나. 학습별로 묶은 히트맵", "위는 처방, 아래는 방치. 진할수록 크다.");
const perLayer = layers.map((label) => ({ label, rows: 1 }));
new StepMap(host(lanes), { ...heat, groups: perLayer, rowHeight: 20, ticks: false }).update({ ...view, columns: norms.cured, name: "처방" });
new StepMap(host(lanes), { ...heat, groups: perLayer, rowHeight: 20 }).update({ ...view, columns: norms.run, name: "방치" });
const byLayer = section("다. 층별로 묶은 히트맵", "층마다 위 줄은 처방, 아래 줄은 방치.");
new StepMap(host(byLayer), { ...heat, groups: layers.map((label) => ({ label, rows: 2 })), rowHeight: 14 }).update({
  ...view,
  columns: steps.map((step, i) => ({ step, values: [0, 1, 2].flatMap((l) => [norms.cured[i].values[l], norms.run[i].values[l]]) })),
});

// ---- neurons: when did they die?

title("뉴런 지도 초안");
const responsive = (r: Run) => r.measure().train.responsive.flatMap((l) => [...l]);
const neurons = { cured: columns(cured, responsive), run: columns(run, responsive) };
const map: Omit<StepMapOptions, "palette"> = {
  label: "뉴런 지도", totalSteps: 4000, rowHeight: 2, groups: [{ label: "1층", rows: 32 }, { label: "2층", rows: 32 }],
};
function pair(parent: HTMLElement, palette: StepMapOptions["palette"], order = (v: ArrayLike<number>): ArrayLike<number> => v): void {
  const sorted = (c: Column[]) => c.map(({ step, values }) => ({ step, values: order(values) }));
  new StepMap(host(parent), { ...map, palette, ticks: false }).update({ ...view, columns: sorted(neurons.cured), name: "처방" });
  new StepMap(host(parent), { ...map, palette }).update({ ...view, columns: sorted(neurons.run), name: "방치" });
}
pair(section("가. 반응 비율", "검정은 죽은 뉴런. 파랑은 진할수록 많은 데이터에 반응한다."), neuronPalette);
pair(section("나. 죽음과 삶만", "검정은 죽은 뉴런, 하늘색은 산 뉴런."), deathPalette);
const deadFor = (n: number) => neurons.run.filter((c) => c.values[n] === 0).length;
const order = [0, 32].flatMap((from) => Array.from({ length: 32 }, (_, i) => from + i).sort((a, b) => deadFor(b) - deadFor(a)));
pair(section("다. 오래 죽은 순으로 정렬", "방치한 학습에서 죽어 있던 시간이 긴 뉴런을 위에 놓는다."), deathPalette, (v) => order.map((n) => v[n]));

// ---- boundary: what has it learned?

title("결정 경계 초안");
const EXTENT = 1.25;
for (const [name, note, style] of [
  ["가. 확신 정도", "색이 옅을수록 망설인다. 검은 선에서 판단이 바뀐다.", "confidence"],
  ["나. 두 영역", "어느 쪽으로 판단하는지만 칠한다.", "sides"],
  ["다. 경계선만", "판단이 바뀌는 선만 그린다.", "line"],
] as [string, string, BoundaryStyle][]) {
  const row = host(section(name, `${note} 왼쪽부터 80스텝, 처방 4,000스텝, 방치 4,000스텝.`));
  row.className = "boundaries";
  for (const [r, step] of [[run, BRANCH], [cured, 4000], [run, 4000]] as const) {
    const { network, params, settings } = r.seek(step);
    new Boundary(host(row), `${name} ${step}스텝`, run.data.train, EXTENT, style)
      .update(network.grid(params, settings.activation, 60, EXTENT));
  }
}
document.title = "ready";
