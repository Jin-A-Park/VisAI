/** Colours for canvas charts come from the CSS variables in style.css, so both follow one source. */
export type Rgb = readonly [number, number, number];

const probe = document.createElement("canvas");
probe.width = probe.height = 1;
const context = probe.getContext("2d", { willReadFrequently: true })!;

/** Reading a computed style forces layout, which is far too slow to repeat on every frame. */
const known = new Map<string, Rgb>();

export function cssColor(variable: string): Rgb {
  let color = known.get(variable);
  if (!color) known.set(variable, color = readColor(variable));
  return color;
}

function readColor(variable: string): Rgb {
  // light-dark() is only resolved on a real property, so read it back through one.
  const node = document.createElement("span");
  node.style.color = `var(${variable})`;
  document.body.append(node);
  context.clearRect(0, 0, 1, 1);
  context.fillStyle = getComputedStyle(node).color;
  node.remove();
  context.fillRect(0, 0, 1, 1);
  const [r, g, b] = context.getImageData(0, 0, 1, 1).data;
  return [r, g, b];
}

/** Colour at `t` in [0, 1] along evenly spaced stops. */
export function mix(stops: readonly Rgb[], t: number): Rgb {
  const position = Math.min(Math.max(t, 0), 1) * (stops.length - 1);
  const i = Math.min(Math.floor(position), stops.length - 2);
  const share = position - i;
  const [a, b] = [stops[i], stops[i + 1]];
  return [0, 1, 2].map((c) => Math.round(a[c] + (b[c] - a[c]) * share)) as unknown as Rgb;
}

const listeners: (() => void)[] = [];
export function onThemeChange(callback: () => void): void { listeners.push(callback); }

function reload(): void {
  known.clear();
  for (const listener of listeners) listener();
}
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", reload);
new MutationObserver(reload).observe(document.documentElement, { attributeFilter: ["data-theme"] });
// In development, repaint the canvases when style.css is saved. The new stylesheet needs a moment to load.
import.meta.hot?.on("vite:afterUpdate", () => setTimeout(reload, 300));
