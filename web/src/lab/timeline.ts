import { scaleLinear, scaleLog, scaleSqrt } from "d3-scale";
import { area, line } from "d3-shape";

export interface Point { readonly step: number; readonly value: number }

/** The two sides of the comparison, plus the past they share. Colour and dash follow the role everywhere. */
export type Role = "shared" | "neglect" | "treated";

export interface Series {
  readonly role: Role;
  readonly label: string;
  readonly points: readonly Point[];
}

export interface TimelineOptions {
  readonly label: string;
  readonly totalSteps: number;
  readonly domain: readonly [number, number];
  readonly yTicks: readonly number[];
  readonly log?: boolean;
  /** "early" stretches the first steps, where the outcome is decided. */
  readonly time?: "even" | "early";
  readonly height?: number;
  /** Fill the space between treated and neglect. */
  readonly gap?: boolean;
}

export interface TimelineView {
  readonly series: readonly Series[];
  readonly cursor?: number;
  readonly branch?: number;
}

/** Left and right edges are shared by every chart with a time axis, so that steps line up. */
export const MARGIN = { top: 14, right: 64, bottom: 24, left: 48 };

export function timeScale(width: number, totalSteps: number, time: "even" | "early" = "early") {
  const scale = time === "even" ? scaleLinear() : scaleSqrt();
  return scale.domain([0, totalSteps]).range([MARGIN.left, width - MARGIN.right]).clamp(true);
}

/** Tick labels that fit, for the bottom of a chart. */
export function timeTicks(x: (step: number) => number, totalSteps: number, y: number, time: "even" | "early" = "early"): SVGElement[] {
  const nodes: SVGElement[] = [];
  let last = -Infinity;
  for (const tick of (time === "even" ? EVEN_TICKS : EARLY_TICKS).filter((t) => t <= totalSteps)) {
    if (x(tick) - last < 30) continue;
    last = x(tick);
    nodes.push(element("text", { class: "tick", x: last, y, "text-anchor": "middle" }, tick.toLocaleString("ko")));
  }
  return nodes;
}

const EARLY_TICKS = [0, 100, 300, 800, 1500, 2500, 4000];
const EVEN_TICKS = [0, 1000, 2000, 3000, 4000];
const SVG = "http://www.w3.org/2000/svg";

export function element(name: string, attributes: Record<string, string | number>, text?: string): SVGElement {
  const node = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, String(value));
  if (text !== undefined) node.textContent = text;
  return node;
}

export class Timeline {
  private readonly svg: SVGSVGElement;
  private readonly options: TimelineOptions;
  private view: TimelineView = { series: [] };
  private width = 0;

  constructor(host: HTMLElement, options: TimelineOptions, onPoint?: (step: number) => void) {
    this.options = options;
    this.svg = element("svg", { role: "img", "aria-label": options.label, class: "timeline" }) as SVGSVGElement;
    host.append(this.svg);
    new ResizeObserver(() => {
      // Drawing changes the page height, which must not happen inside the observer itself.
      requestAnimationFrame(() => {
        if (host.clientWidth === this.width) return;
        this.width = host.clientWidth;
        this.draw();
      });
    }).observe(host);
    if (onPoint) {
      const report = (event: PointerEvent) =>
        onPoint(this.x().invert(event.clientX - this.svg.getBoundingClientRect().left));
      this.svg.addEventListener("pointerdown", (event) => {
        this.svg.setPointerCapture(event.pointerId);
        report(event);
      });
      this.svg.addEventListener("pointermove", (event) => { if (event.buttons) report(event); });
      this.svg.classList.add("scrubbable");
    }
  }

  update(view: TimelineView): void {
    this.view = view;
    this.draw();
  }

  private x() {
    return timeScale(this.width, this.options.totalSteps, this.options.time);
  }

  private draw(): void {
    if (this.width === 0) return;
    const { totalSteps, domain, yTicks, log, time, height = 180, gap } = this.options;
    const { series, cursor, branch } = this.view;
    const bottom = height - MARGIN.bottom;
    const x = this.x();
    const y = (log ? scaleLog() : scaleLinear()).domain(domain).range([bottom, MARGIN.top]).clamp(true);
    const right = this.width - MARGIN.right;
    const nodes: SVGElement[] = [];

    for (const tick of yTicks) {
      nodes.push(element("line", { class: tick === domain[0] ? "axis" : "grid", x1: MARGIN.left, x2: right, y1: y(tick), y2: y(tick) }));
      nodes.push(element("text", { class: "tick", x: MARGIN.left - 8, y: y(tick) + 4, "text-anchor": "end" }, String(tick)));
    }
    nodes.push(...timeTicks(x, totalSteps, height - 6, time));

    const neglect = series.find((s) => s.role === "neglect");
    const treated = series.find((s) => s.role === "treated");
    if (gap && neglect && treated) nodes.push(...this.gapBetween(neglect.points, treated.points, x, y));

    if (branch !== undefined) {
      nodes.push(element("line", { class: "branch", x1: x(branch), x2: x(branch), y1: MARGIN.top, y2: bottom }));
    }
    const path = line<Point>((p) => x(p.step), (p) => y(p.value));
    for (const { role, points } of series) {
      nodes.push(element("path", { class: `line ${role}`, d: path(points as Point[]) ?? "" }));
    }

    const ends = series.filter((s) => s.role !== "shared" || series.length === 1)
      .flatMap((s) => (s.points.length ? [{ ...s, end: s.points[s.points.length - 1] }] : []))
      .map((s) => ({ ...s, y: y(s.end.value), text: y(s.end.value) + 4 }))
      .sort((a, b) => a.y - b.y);
    if (ends.length === 2 && ends[1].text - ends[0].text < 15) {
      const middle = Math.min(Math.max((ends[0].text + ends[1].text) / 2, MARGIN.top + 12), bottom - 4);
      ends[0].text = middle - 7.5;
      ends[1].text = middle + 7.5;
    }
    for (const { role, label, end, y: cy, text } of ends) {
      nodes.push(element("circle", { class: `end ${role}`, cx: x(end.step), cy, r: 4 }));
      if (role !== "shared") nodes.push(element("text", { class: "end-label", x: x(end.step) + 9, y: text }, label));
    }
    if (cursor !== undefined) {
      nodes.push(element("line", { class: "cursor", x1: x(cursor), x2: x(cursor), y1: MARGIN.top, y2: bottom }));
    }
    this.svg.setAttribute("width", String(this.width));
    this.svg.setAttribute("height", String(height));
    this.svg.replaceChildren(...nodes);
  }

  /** Two fills, so that a remedy that makes things worse does not look like a gain. */
  private gapBetween(
    neglect: readonly Point[], treated: readonly Point[],
    x: (step: number) => number, y: (value: number) => number,
  ): SVGElement[] {
    const other = new Map(neglect.map((p) => [p.step, p.value]));
    const pairs = treated.flatMap(({ step, value }) => {
      const against = other.get(step);
      return against === undefined ? [] : [{ step, value, against }];
    });
    const fill = (keep: (p: (typeof pairs)[number]) => number) =>
      area<(typeof pairs)[number]>((p) => x(p.step), (p) => y(p.against), (p) => y(keep(p)))(pairs) ?? "";
    return [
      element("path", { class: "gap better", d: fill((p) => Math.min(p.value, p.against)) }),
      element("path", { class: "gap worse", d: fill((p) => Math.max(p.value, p.against)) }),
    ];
  }
}
