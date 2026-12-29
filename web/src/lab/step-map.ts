import { type Rgb, onThemeChange } from "./theme.ts";
import { MARGIN, element, timeScale, timeTicks } from "./timeline.ts";

export interface Column { readonly step: number; readonly values: ArrayLike<number> }
export interface RowGroup { readonly label: string; readonly rows: number }

export interface StepMapOptions {
  readonly label: string;
  readonly totalSteps: number;
  readonly groups: readonly RowGroup[];
  readonly rowHeight: number;
  /** Called again after a theme change, so it must read its colours each time. */
  readonly palette: () => (value: number) => Rgb;
  /** Leave out the step numbers when another map sits directly below. */
  readonly ticks?: boolean;
}

export interface StepMapView {
  /** Names what `columns` holds. Repainting is skipped while this and the visible range stay the same. */
  readonly id?: string;
  readonly columns: readonly Column[];
  /** Columns after this step are not drawn. */
  readonly until: number;
  readonly cursor?: number;
  readonly branch?: number;
  readonly name?: string;
}

const GROUP_GAP = 3;
const TOP = 4;

/** Rows by training step, one coloured cell per recorded value, on the same time axis as Timeline. */
export class StepMap {
  private readonly canvas = document.createElement("canvas");
  private readonly svg = element("svg", { role: "img", class: "overlay" }) as SVGSVGElement;
  private readonly options: StepMapOptions;
  private view: StepMapView = { columns: [], until: 0 };
  private width = 0;
  private drawn = { key: "", count: 0, until: 0 };

  constructor(host: HTMLElement, options: StepMapOptions, onPoint?: (step: number) => void) {
    this.options = options;
    host.classList.add("step-map");
    this.svg.setAttribute("aria-label", options.label);
    host.append(this.canvas, this.svg);
    new ResizeObserver(() => requestAnimationFrame(() => {
      if (host.clientWidth === this.width) return;
      this.width = host.clientWidth;
      this.draw();
    })).observe(host);
    onThemeChange(() => { this.drawn = { key: "", count: 0, until: 0 }; this.draw(); });
    if (onPoint) {
      const report = (event: PointerEvent) =>
        onPoint(timeScale(this.width, options.totalSteps).invert(event.clientX - this.svg.getBoundingClientRect().left));
      this.svg.addEventListener("pointerdown", (event) => { this.svg.setPointerCapture(event.pointerId); report(event); });
      this.svg.addEventListener("pointermove", (event) => { if (event.buttons) report(event); });
      this.svg.classList.add("scrubbable");
    }
  }

  update(view: StepMapView): void {
    this.view = view;
    this.draw();
  }

  private draw(): void {
    if (this.width === 0) return;
    const { groups, rowHeight, totalSteps, ticks = true } = this.options;
    const { columns, until, cursor, branch, name } = this.view;
    const x = timeScale(this.width, totalSteps);
    let bottom = TOP - GROUP_GAP;
    const tops = groups.map(({ rows }) => {
      const top = bottom + GROUP_GAP;
      bottom = top + rows * rowHeight;
      return top;
    });
    const height = bottom + (ticks ? MARGIN.bottom - 4 : 4);

    // Moving the cursor changes only the overlay.
    let count = 0;
    while (count < columns.length && columns[count].step <= until) count++;
    const key = [this.width, height, this.view.id, devicePixelRatio].join();
    const { drawn } = this;
    const grows = key === drawn.key && count >= drawn.count && until >= drawn.until;
    if (!grows || count !== drawn.count || until !== drawn.until) {
      if (!grows) this.clear(height);
      // The last column drawn before now also has to stretch to its successor.
      const first = grows ? Math.max(0, drawn.count - 1) : 0;
      this.paint(columns.slice(first, count), until, x, tops);
      this.drawn = { key, count, until };
    }

    const nodes = groups.map(({ label, rows }, i) => element("text",
      { class: "tick", x: MARGIN.left - 8, y: tops[i] + (rows * rowHeight) / 2 + 4, "text-anchor": "end" }, label));
    if (ticks) nodes.push(...timeTicks(x, totalSteps, height - 4));
    if (name) nodes.push(element("text", { class: "end-label", x: this.width - MARGIN.right + 9, y: (TOP + bottom) / 2 + 4 }, name));
    // Cells can be as dark as the lines, so each line gets a light edge.
    for (const [name, step] of [["branch", branch], ["cursor", cursor]] as const) {
      if (step === undefined) continue;
      const ends = { x1: x(step), x2: x(step), y1: 0, y2: bottom };
      nodes.push(element("line", { class: "halo", ...ends }), element("line", { class: name, ...ends }));
    }
    this.svg.setAttribute("width", String(this.width));
    this.svg.setAttribute("height", String(height));
    this.svg.replaceChildren(...nodes);
  }

  private clear(height: number): void {
    this.canvas.width = Math.round(this.width * devicePixelRatio);
    this.canvas.height = Math.round(height * devicePixelRatio);
    this.canvas.style.width = `${this.width}px`;
    this.canvas.style.height = `${height}px`;
  }

  private paint(columns: readonly Column[], until: number, x: (step: number) => number, tops: number[]): void {
    const { groups, rowHeight, palette } = this.options;
    const scale = devicePixelRatio;
    if (columns.length === 0) return;

    // One pixel per value first, then stretch each column: far fewer canvas calls than a rectangle per cell.
    const rows = groups.reduce((sum, g) => sum + g.rows, 0);
    const image = new ImageData(columns.length, rows);
    const color = palette();
    columns.forEach(({ values }, c) => {
      for (let r = 0; r < rows; r++) {
        const [red, green, blue] = color(values[r]);
        image.data.set([red, green, blue, 255], 4 * (r * columns.length + c));
      }
    });
    const cells = document.createElement("canvas");
    cells.width = columns.length;
    cells.height = rows;
    cells.getContext("2d")!.putImageData(image, 0, 0);

    const context = this.canvas.getContext("2d")!;
    context.imageSmoothingEnabled = false;
    columns.forEach(({ step }, c) => {
      const left = Math.round(x(step) * scale);
      const right = Math.round(x(columns[c + 1]?.step ?? Math.max(until, step)) * scale);
      let row = 0;
      groups.forEach((group, g) => {
        context.drawImage(cells, c, row, 1, group.rows,
          left, Math.round(tops[g] * scale), Math.max(right - left, 1), Math.round(group.rows * rowHeight * scale));
        row += group.rows;
      });
    });
  }
}
