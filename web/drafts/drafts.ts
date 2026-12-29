import { Run } from "../src/engine/run.ts";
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
document.title = "ready";
