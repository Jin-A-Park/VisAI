/** Phases of one practice, and what the learner has answered so far. No DOM and no training here. */
export type Phase = "observe" | "diagnose" | "intervene" | "compare";

export interface Attempt {
  readonly run: string;
  readonly step: number;
  readonly remedy: string;
}

export interface LabState {
  readonly phase: Phase;
  readonly cause?: string;
  readonly evidence?: string;
  readonly attempts: readonly Attempt[];
}

export type Action =
  | { type: "observed" }
  | { type: "diagnosed"; cause: string; evidence: string }
  | { type: "intervened"; step: number; remedy: string }
  | { type: "retry" };

export const initialState: LabState = { phase: "observe", attempts: [] };

export function reduce(state: LabState, action: Action): LabState {
  if (action.type === "observed" && state.phase === "observe") return { ...state, phase: "diagnose" };
  if (action.type === "diagnosed" && state.phase === "diagnose") {
    return { ...state, phase: "intervene", cause: action.cause, evidence: action.evidence };
  }
  if (action.type === "intervened" && state.phase === "intervene") {
    const attempt = { run: `attempt-${state.attempts.length + 1}`, step: action.step, remedy: action.remedy };
    return { ...state, phase: "compare", attempts: [...state.attempts, attempt] };
  }
  if (action.type === "retry" && state.phase === "compare") return { ...state, phase: "intervene" };
  return state;
}
