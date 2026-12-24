/**
 * Lockstep `omp-gym` NDJSON Worker (Bun + real `oh-my-pi` tools & LSP diagnostics!).
 *
 * Analogous to 274bot's lockstep combat engine, but for general coding leaf agents:
 *   - Imports `oh-my-pi`'s ACTUAL `ReadTool`, `EditTool`, `WriteTool`, `GrepTool`, `GlobTool`,
 *     and `LspTool` directly from the local `oh-my-pi` checkout (zero fork required!).
 *   - Keeps one isolated temp workspace & warm LSP server per worker for fast deterministic
 *     `reset` / `step` RLVR rollouts over stdin/stdout NDJSON.
 *   - Computes real, deterministic multi-tier rewards from:
 *       1. Tool schema + execution success in real `omp` tools
 *       2. Real `omp` LSP diagnostics delta (clangd / rust-analyzer / tsc / Python AST)
 *       3. Real test command pass/fail (pytest / cargo test / cc / bun test)
 */

import * as fs from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";
import * as readline from "node:readline";
import { spawnSync } from "node:child_process";

const OMP_ROOT = process.env.OMP_SRC_DIR || "/Users/acfrazier/experiments/oh-my-pi";
const { Settings } = await import(path.join(OMP_ROOT, "packages/coding-agent/src/config/settings.ts"));
const { ReadTool } = await import(path.join(OMP_ROOT, "packages/coding-agent/src/tools/read.ts"));
const { WriteTool } = await import(path.join(OMP_ROOT, "packages/coding-agent/src/tools/write.ts"));
const { GrepTool } = await import(path.join(OMP_ROOT, "packages/coding-agent/src/tools/grep.ts"));
const { GlobTool } = await import(path.join(OMP_ROOT, "packages/coding-agent/src/tools/glob.ts"));
const { EditTool } = await import(path.join(OMP_ROOT, "packages/coding-agent/src/edit/index.ts"));
const { LspTool } = await import(path.join(OMP_ROOT, "packages/coding-agent/src/lsp/tool.ts"));

interface ResetReq {
	cmd: "reset";
	files: Record<string, string>;
	target_file?: string;
	enable_lsp?: boolean;
}

interface StepReq {
	cmd: "step";
	tool: string;
	args: Record<string, unknown>;
	target_file?: string;
	test_cmd?: string;
	expected_tools?: string[];
	must_ground?: string[];
	enable_lsp?: boolean;
}

interface PingReq {
	cmd: "ping";
}

interface ShutdownReq {
	cmd: "shutdown";
}

type GymReq = ResetReq | StepReq | PingReq | ShutdownReq;

function makeToolSession(cwd: string, enableLsp: boolean) {
	const settings = Settings.isolated({
		"lsp.diagnosticsOnEdit": enableLsp,
		"edit.mode": "replace",
		"edit.enforceSeenLines": false,
	});
	return {
		cwd,
		hasUI: false,
		enableLsp,
		getSessionFile: () => null,
		getSessionSpawns: () => "*",
		getArtifactsDir: () => null,
		getSessionId: () => "omp-gym-lockstep",
		getPlanModeState: () => undefined,
		settings,
	};
}

function extractText(result: unknown): string {
	if (!result || typeof result !== "object") return String(result ?? "");
	const r = result as { content?: Array<{ type?: string; text?: string }> };
	if (Array.isArray(r.content)) {
		return r.content
			.filter(c => c && c.type === "text" && typeof c.text === "string")
			.map(c => c.text)
			.join("\n");
	}
	return JSON.stringify(result);
}

/** Fast deterministic Python AST + unbound-name static diagnostic check (<5ms). */
function runPythonDiagnostics(absPath: string): { errors: number; text: string; engine: string } {
	const pyScript = `
import ast, builtins, sys, json
p = sys.argv[1]
src = open(p, 'r', encoding='utf-8').read()
diags = []
try:
    tree = ast.parse(src, filename=p)
except SyntaxError as e:
    diags.append(f"error[L{e.lineno}]: SyntaxError: {e.msg}")
    print(json.dumps({"errors": len(diags), "text": "\\n".join(diags)}))
    sys.exit(0)

# Collect defined names (imports, defs, classes, args, assignments, comprehensions)
builtins_set = set(dir(builtins)) | {"__name__", "__file__", "__doc__", "True", "False", "None"}
class Checker(ast.NodeVisitor):
    def __init__(self):
        self.scopes = [set(builtins_set)]
    def define(self, name):
        self.scopes[-1].add(name)
    def is_defined(self, name):
        return any(name in s for s in reversed(self.scopes))
    def visit_Module(self, node):
        # Pre-collect top-level defs/imports/assigns
        for n in node.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.define(n.name)
            elif isinstance(n, ast.Import):
                for a in n.names:
                    self.define(a.asname or a.name.split('.')[0])
            elif isinstance(n, ast.ImportFrom):
                for a in n.names:
                    if a.name != '*': self.define(a.asname or a.name)
            elif isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Name): self.define(t.id)
            elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
                self.define(n.target.id)
        self.generic_visit(node)
    def visit_FunctionDef(self, node):
        self.define(node.name)
        scope = set()
        for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
            scope.add(a.arg)
        if node.args.vararg: scope.add(node.args.vararg.arg)
        if node.args.kwarg: scope.add(node.args.kwarg.arg)
        # Pre-collect local assignments/imports/defs
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                scope.add(sub.id)
            elif isinstance(sub, ast.ExceptHandler) and sub.name:
                scope.add(sub.name)
            elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and sub is not node:
                scope.add(sub.name)
            elif isinstance(sub, ast.Import):
                for al in sub.names: scope.add(al.asname or al.name.split('.')[0])
            elif isinstance(sub, ast.ImportFrom):
                for al in sub.names:
                    if al.name != '*': scope.add(al.asname or al.name)
        self.scopes.append(scope)
        for st in node.body:
            self.visit(st)
        self.scopes.pop()
    visit_AsyncFunctionDef = visit_FunctionDef
    def visit_ClassDef(self, node):
        self.define(node.name)
        self.scopes.append(set())
        for st in node.body:
            self.visit(st)
        self.scopes.pop()
    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load) and not self.is_defined(node.id):
            diags.append(f"error[L{node.lineno}]: undefined name '{node.id}'")
Checker().visit(tree)
print(json.dumps({"errors": len(diags), "text": "\\n".join(diags[:8])}))
`;
	const proc = spawnSync("python3", ["-c", pyScript, absPath], { encoding: "utf-8", timeout: 5000 });
	try {
		const parsed = JSON.parse((proc.stdout || "").trim());
		return { errors: Number(parsed.errors || 0), text: String(parsed.text || ""), engine: "python-ast" };
	} catch {
		return { errors: 1, text: (proc.stderr || "python-ast failed").slice(0, 300), engine: "python-ast" };
	}
}

/** Run real `omp` LspTool diagnostics (clangd / rust-analyzer / tsserver) with instant AST/compiler fallback. */
async function getDiagnostics(
	sandboxDir: string,
	relFile: string | undefined,
	enableLsp: boolean,
): Promise<{ errors: number; text: string; engine: string }> {
	if (!relFile) return { errors: 0, text: "", engine: "none" };
	const absPath = path.resolve(sandboxDir, relFile);
	const ext = path.extname(relFile).toLowerCase();

	if (ext === ".py") {
		return runPythonDiagnostics(absPath);
	}

	if (enableLsp) {
		try {
			const session = makeToolSession(sandboxDir, true);
			const lsp = new LspTool(session);
			const res = await lsp.execute("lsp-diag", { action: "diagnostics", file: relFile });
			const txt = extractText(res);
			// Count error lines reported by omp's real LspTool!
			if (txt && !txt.includes("No language server") && !txt.includes("LSP server not found")) {
				const errLines = txt
					.split("\n")
					.filter(l => /\berror\b/i.test(l) && !/\b0 errors?\b/i.test(l));
				return { errors: errLines.length, text: txt.slice(0, 800), engine: "omp-lsp" };
			}
		} catch {
			// Fall through to compiler check below
		}
	}

	if (ext === ".c" || ext === ".h") {
		const proc = spawnSync("cc", ["-fsyntax-only", "-Wall", absPath], {
			cwd: sandboxDir,
			encoding: "utf-8",
			timeout: 5000,
		});
		const out = (proc.stderr || "").trim();
		const errs = proc.status === 0 ? 0 : Math.max(1, out.split("\n").filter(l => l.includes("error:")).length);
		return { errors: errs, text: out.slice(0, 600), engine: "cc-syntax" };
	}

	if (ext === ".ts" || ext === ".tsx") {
		const proc = spawnSync("tsc", ["--noEmit", "--strict", absPath], {
			cwd: sandboxDir,
			encoding: "utf-8",
			timeout: 8000,
		});
		const out = ((proc.stdout || "") + "\n" + (proc.stderr || "")).trim();
		const errs = proc.status === 0 ? 0 : Math.max(1, out.split("\n").filter(l => l.includes("error TS")).length);
		return { errors: errs, text: out.slice(0, 600), engine: "tsc" };
	}

	if (ext === ".rs") {
		const proc = spawnSync("rustc", ["--crate-type", "lib", "--emit=metadata", "-o", path.join(sandboxDir, ".check.rmeta"), absPath], {
			cwd: sandboxDir,
			encoding: "utf-8",
			timeout: 8000,
		});
		const out = (proc.stderr || "").trim();
		const errs = proc.status === 0 ? 0 : Math.max(1, out.split("\n").filter(l => /^error(\[|:)/.test(l) && !l.startsWith("error: aborting")).length);
		return { errors: errs, text: out.slice(0, 600), engine: "rustc" };
	}

	return { errors: 0, text: "", engine: "none" };
}

function runTestCmd(sandboxDir: string, testCmd: string | undefined): { ran: boolean; passed: boolean; output: string } {
	if (!testCmd) return { ran: false, passed: false, output: "" };
	const env = { ...process.env, PATH: `${process.env.HOME || ""}/.cargo/bin:${process.env.PATH || ""}` };
	const proc = spawnSync("bash", ["-c", testCmd], {
		cwd: sandboxDir,
		encoding: "utf-8",
		timeout: 8000,
		env,
	});
	const out = ((proc.stdout || "") + "\n" + (proc.stderr || "")).trim();
	return { ran: true, passed: proc.status === 0, output: out.slice(0, 800) };
}

async function main() {
	const sandboxDir = await fs.mkdtemp(path.join(os.tmpdir(), "omp-gym-"));
	let lastDiagErrors = 0;

	const writeLine = (obj: unknown) => {
		process.stdout.write(JSON.stringify(obj) + "\n");
	};

	const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
	for await (const rawLine of rl) {
		const line = rawLine.trim();
		if (!line) continue;
		let req: GymReq;
		try {
			req = JSON.parse(line) as GymReq;
		} catch (e) {
			writeLine({ ok: false, error: `Invalid JSON: ${String(e)}` });
			continue;
		}

		if (req.cmd === "ping") {
			writeLine({ ok: true, sandboxDir, ompRoot: OMP_ROOT });
			continue;
		}

		if (req.cmd === "shutdown") {
			await fs.rm(sandboxDir, { recursive: true, force: true }).catch(() => {});
			writeLine({ ok: true, bye: true });
			process.exit(0);
		}

		if (req.cmd === "reset") {
			try {
				// Clean previous files inside sandbox (keep dir itself so LSP workspace root stays warm!)
				const entries = await fs.readdir(sandboxDir);
				for (const ent of entries) {
					await fs.rm(path.join(sandboxDir, ent), { recursive: true, force: true });
				}
				for (const [rel, content] of Object.entries(req.files || {})) {
					const full = path.resolve(sandboxDir, rel);
					if (!full.startsWith(sandboxDir)) throw new Error(`Path escape blocked: ${rel}`);
					await fs.mkdir(path.dirname(full), { recursive: true });
					await fs.writeFile(full, content, "utf-8");
				}
				const diag = await getDiagnostics(sandboxDir, req.target_file, Boolean(req.enable_lsp));
				lastDiagErrors = diag.errors;
				writeLine({
					ok: true,
					sandboxDir,
					diag_errors: diag.errors,
					diag_text: diag.text,
					diag_engine: diag.engine,
				});
			} catch (e) {
				writeLine({ ok: false, error: String(e) });
			}
			continue;
		}

		if (req.cmd === "step") {
			const enableLsp = Boolean(req.enable_lsp);
			const session = makeToolSession(sandboxDir, enableLsp);
			const toolName = String(req.tool || "");
			const args = req.args || {};
			let toolOk = false;
			let toolOut = "";
			let mutated = false;

			try {
				if (toolName === "read") {
					const res = await new ReadTool(session).execute("gym-read", args as any);
					toolOut = extractText(res);
					toolOk = true;
				} else if (toolName === "grep") {
					const res = await new GrepTool(session).execute("gym-grep", args as any);
					toolOut = extractText(res);
					toolOk = true;
				} else if (toolName === "glob" || toolName === "find") {
					const res = await new GlobTool(session).execute("gym-glob", args as any);
					toolOut = extractText(res);
					toolOk = true;
				} else if (toolName === "edit") {
					const mode = "edits" in args ? "hashline" : "replace";
					const res = (await new EditTool(session, mode as any).execute("gym-edit", args as any)) as any;
					toolOut = extractText(res);
					const isErr = Boolean(res?.isError) || /^(old_string|new_string|Nothing was edited|Error|Failed)/i.test(toolOut.trim());
					toolOk = !isErr;
					mutated = toolOk;
				} else if (toolName === "write") {
					const res = (await new WriteTool(session).execute("gym-write", args as any)) as any;
					toolOut = extractText(res);
					toolOk = !Boolean(res?.isError);
					mutated = toolOk;
				} else if (toolName === "lsp") {
					const res = await new LspTool(session).execute("gym-lsp", args as any);
					toolOut = extractText(res);
					toolOk = true;
				} else if (toolName === "bash") {
					const cmd = String((args as any).command || "");
					if (!cmd || /\b(rm\s+-rf\s+\/|sudo|mkfs|dd\s+if=)\b/.test(cmd)) {
						throw new Error("Blocked unsafe or empty bash command");
					}
					const proc = spawnSync("bash", ["-lc", cmd], {
						cwd: sandboxDir,
						encoding: "utf-8",
						timeout: 5000,
					});
					toolOut = ((proc.stdout || "") + "\n" + (proc.stderr || "")).trim().slice(0, 1200);
					toolOk = proc.status === 0;
				} else {
					throw new Error(`Unknown tool: ${toolName}`);
				}
			} catch (e) {
				toolOk = false;
				toolOut = `ToolError: ${String(e)}`.slice(0, 600);
			}

			const diagBefore = lastDiagErrors;
			const diagAfter = mutated
				? await getDiagnostics(sandboxDir, req.target_file, enableLsp)
				: { errors: lastDiagErrors, text: "", engine: "unchanged" };
			lastDiagErrors = diagAfter.errors;

			const testRes = mutated ? runTestCmd(sandboxDir, req.test_cmd) : { ran: false, passed: false, output: "" };

			// Deterministic multi-tier Boundary-Value RLVR reward in [0.0, 1.0]!
			let reward = 0.0;
			const argsStr = JSON.stringify(args);
			const toolExpected = !req.expected_tools || req.expected_tools.includes(toolName);
			const grounded = !req.must_ground || req.must_ground.every(tok => argsStr.includes(tok));

			if (req.test_cmd) {
				// Edit / bug-fix episode reward:
				if (toolOk) reward += 0.20;
				if (toolExpected && grounded) reward += 0.15;
				if (mutated && diagAfter.errors === 0) reward += 0.25;
				else if (mutated && diagAfter.errors < diagBefore) reward += 0.15;
				if (testRes.ran && testRes.passed) reward += 0.40;
			} else {
				// Navigation / read / grep / lsp episode reward:
				if (toolOk) reward += 0.35;
				if (toolExpected) reward += 0.30;
				if (grounded) reward += 0.35;
			}

			writeLine({
				ok: toolOk,
				output: toolOut.slice(0, 1200),
				mutated,
				diag_before: diagBefore,
				diag_after: diagAfter.errors,
				diag_text: diagAfter.text,
				diag_engine: diagAfter.engine,
				test_ran: testRes.ran,
				test_passed: testRes.passed,
				test_output: testRes.output,
				tool_expected: toolExpected,
				grounded,
				reward: Math.round(reward * 10000) / 10000,
			});
			continue;
		}

		writeLine({ ok: false, error: `Unknown cmd` });
	}
}

main().catch(err => {
	process.stderr.write(String(err) + "\n");
	process.exit(1);
});
