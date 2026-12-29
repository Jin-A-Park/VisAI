import type { Dataset } from "../engine/data.ts";
import { sigmoid } from "../engine/math.ts";
import { cssColor, mix, onThemeChange } from "./theme.ts";

export type BoundaryStyle = "confidence" | "sides" | "line";

/** Which class the network would give each place in the plane, with the training points on top. */
export class Boundary {
  private readonly canvas = document.createElement("canvas");
  private readonly data: Dataset;
  private readonly extent: number;
  private readonly style: BoundaryStyle;
  private grid?: Float32Array;

  constructor(host: HTMLElement, label: string, data: Dataset, extent: number, style: BoundaryStyle = "confidence") {
    this.data = data;
    this.extent = extent;
    this.style = style;
    this.canvas.className = "boundary";
    this.canvas.setAttribute("role", "img");
    this.canvas.setAttribute("aria-label", label);
    host.append(this.canvas);
    new ResizeObserver(() => requestAnimationFrame(() => this.draw())).observe(this.canvas);
    onThemeChange(() => this.draw());
  }

  update(grid: Float32Array): void {
    this.grid = grid;
    this.draw();
  }

  private draw(): void {
    const { grid, canvas, data, extent } = this;
    const size = Math.round(canvas.clientWidth * devicePixelRatio);
    if (!grid || size === 0) return;
    if (canvas.width !== size) canvas.width = canvas.height = size;
    const context = canvas.getContext("2d")!;
    const [zero, one, middle, surface] = ["--class-0", "--class-1", "--class-middle", "--surface"].map(cssColor);

    const cells = Math.sqrt(grid.length);
    const image = new ImageData(cells, cells);
    const faded = (c: typeof zero) => mix([surface, c], 0.45);
    const stops = [faded(zero), middle, faded(one)];
    grid.forEach((logit, i) => {
      const p = sigmoid(logit);
      const color = this.style === "line" ? surface : this.style === "sides" ? (logit > 0 ? stops[2] : stops[0]) : mix(stops, p);
      image.data.set([...color, 255], 4 * i);
    });
    const small = document.createElement("canvas");
    small.width = small.height = cells;
    small.getContext("2d")!.putImageData(image, 0, 0);
    context.imageSmoothingEnabled = this.style === "confidence";
    context.drawImage(small, 0, 0, size, size);

    const unit = devicePixelRatio;
    context.strokeStyle = `rgb(${cssColor("--ink")})`;
    context.lineWidth = 1.5 * unit;
    if (this.style !== "sides") this.traceBoundary(context, grid, cells, size / cells);

    const at = (v: number) => ((v / extent + 1) / 2) * size;
    context.lineWidth = unit;
    context.strokeStyle = `rgb(${surface})`;
    const r = Math.max(2.5, size / unit / 90) * unit;
    data.y.forEach((label, i) => {
      const [x, y] = [at(data.x[2 * i]), at(-data.x[2 * i + 1])];
      context.fillStyle = `rgb(${label ? one : zero})`;
      context.beginPath();
      // Shape repeats the class, so it does not rest on colour alone.
      if (label) {
        context.moveTo(x, y - r * 1.3);
        context.lineTo(x + r * 1.2, y + r * 0.9);
        context.lineTo(x - r * 1.2, y + r * 0.9);
        context.closePath();
      } else {
        context.arc(x, y, r, 0, 2 * Math.PI);
      }
      context.fill();
      context.stroke();
    });
  }

  /** The line where the network is undecided, found cell by cell (marching squares). */
  private traceBoundary(context: CanvasRenderingContext2D, grid: Float32Array, cells: number, cell: number): void {
    context.beginPath();
    for (let row = 0; row + 1 < cells; row++) {
      for (let col = 0; col + 1 < cells; col++) {
        const i = row * cells + col;
        const corners = [[col, row, grid[i]], [col + 1, row, grid[i + 1]],
          [col + 1, row + 1, grid[i + cells + 1]], [col, row + 1, grid[i + cells]]];
        const crossings: number[][] = [];
        corners.forEach(([x0, y0, a], k) => {
          const [x1, y1, b] = corners[(k + 1) % 4];
          if (a > 0 === b > 0) return;
          const t = a / (a - b);
          crossings.push([(x0 + (x1 - x0) * t + 0.5) * cell, (y0 + (y1 - y0) * t + 0.5) * cell]);
        });
        for (let k = 0; k + 1 < crossings.length; k += 2) {
          context.moveTo(crossings[k][0], crossings[k][1]);
          context.lineTo(crossings[k + 1][0], crossings[k + 1][1]);
        }
      }
    }
    context.stroke();
  }
}
