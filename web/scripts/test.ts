/**
 * VS Code terminals on Windows may start in "c:\..." rather than "C:\...". Vitest then loads
 * itself twice under both spellings and finds no tests, so start it from the canonical path.
 */
import { spawnSync } from "node:child_process";
import { realpathSync } from "node:fs";
import { join } from "node:path";

const cwd = realpathSync.native(process.cwd());
const vitest = join(cwd, "node_modules", "vitest", "vitest.mjs");
const { status } = spawnSync(process.execPath, [vitest, "run", ...process.argv.slice(2)], { cwd, stdio: "inherit" });
process.exitCode = status ?? 1;
