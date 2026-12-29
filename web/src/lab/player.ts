/**
 * Moves the visible step forward. Speed is even on screen, and the time axis is a square root,
 * so the early steps pass slowly.
 */
export class Player {
  step = 0;
  private from = 0;
  private to = 0;
  private started = 0;
  private duration = 0;
  private frame = 0;
  private readonly onChange: () => void;

  constructor(onChange: () => void) { this.onChange = onChange; }

  get playing(): boolean { return this.frame !== 0; }
  get finished(): boolean { return this.step >= this.to; }

  /** `available` limits playback to what has been trained so far. */
  play(to: number, msForFullAxis: number, fullAxis: number, available: () => number): void {
    this.pause();
    this.to = to;
    this.from = this.step;
    this.duration = (msForFullAxis * (Math.sqrt(to) - Math.sqrt(this.from))) / Math.sqrt(fullAxis);
    this.started = performance.now();
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) this.duration = 0;
    const tick = (now: number) => {
      const progress = this.duration > 0 ? Math.min(1, Math.max(0, (now - this.started) / this.duration)) : 1;
      const root = Math.sqrt(this.from) + progress * (Math.sqrt(this.to) - Math.sqrt(this.from));
      const wanted = progress === 1 ? this.to : Math.floor(root * root);
      const before = this.step;
      this.step = Math.max(this.step, Math.min(wanted, available()));
      this.frame = this.finished ? 0 : requestAnimationFrame(tick);
      if (this.step !== before || this.finished) this.onChange();
    };
    this.frame = requestAnimationFrame(tick);
  }

  pause(): void {
    cancelAnimationFrame(this.frame);
    this.frame = 0;
  }

  skip(): void { this.duration = 0; }
}
