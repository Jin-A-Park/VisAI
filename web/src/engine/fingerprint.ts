import { Run } from "./run.ts";
import { scenarios } from "../scenarios/index.ts";

/**
 * Hash of every parameter bit after 300 steps of each scenario. Two devices that agree here
 * train identically, so a shared (scenario, seed, interventions) means the same thing on both.
 */
export function fingerprint(): string {
  let hash = 0x811c9dc5;
  for (const { spec } of scenarios) {
    const { params } = new Run(spec, 1).seek(300);
    const values = new DataView(new ArrayBuffer(8));
    for (let i = 0; i < params.length; i++) {
      values.setFloat64(0, params[i]); // fixed byte order on every device
      for (let b = 0; b < 8; b++) hash = Math.imul(hash ^ values.getUint8(b), 0x01000193);
    }
  }
  return (hash >>> 0).toString(16).padStart(8, "0");
}

/** Value recorded in Node.js. Changes whenever the engine or a scenario changes on purpose. */
export const EXPECTED_FINGERPRINT = "9a3b341b";
