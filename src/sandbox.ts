import { spawn, type ChildProcessByStdio } from "node:child_process";
import { randomUUID } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { basename, delimiter, join, posix, resolve } from "node:path";
import type { Readable } from "node:stream";
import {
  createBashToolDefinition, createEditToolDefinition, createFindToolDefinition, createGrepToolDefinition,
  createLsToolDefinition, createReadToolDefinition, createWriteToolDefinition, type ToolDefinition,
} from "@earendil-works/pi-coding-agent";
import { type PiToolName, PI_TOOL_NAMES } from "./tools.js";
import { dockerHostPath, type TaskEnvironment } from "./environment.js";
import { LIST_FILES_SCRIPT, MAX_LISTED_FILES, SKIPPED_DIRECTORIES, type WorkspaceFs } from "./tolerant-tools.js";

/**
 * Where bubblewrap shows the workspace to the agent. A short fixed path keeps the long host run
 * directory (with its run UUID) out of the prompt and out of every path the model has to repeat.
 */
export const WORKSPACE_MOUNT = "/workspace";

type Spawned = ChildProcessByStdio<null, Readable, Readable>;
type SpawnOptions = { cwd?: string };
type SpawnHook = { spawn: (command: string, args: string[], options?: SpawnOptions) => Spawned };

/** Host binary pi itself would run (PATH, then pi's managed bin directory). */
function hostBinary(name: "rg" | "fd"): string | undefined {
  const names = name === "fd" ? ["fd", "fdfind"] : ["rg"];
  const dirs = [...(process.env.PATH ?? "").split(delimiter), join(process.env.PI_CODING_AGENT_DIR ?? join(homedir(), ".pi", "agent"), "bin")];
  for (const dir of dirs) for (const candidate of names) {
    const path = join(dir, candidate);
    if (dir && existsSync(path)) return realpathSync(path);
  }
  return undefined;
}

/**
 * Native pi schemas/rendering, with file and process operations isolated from the host.
 *
 * Without an environment every call runs in a fresh bubblewrap namespace over the host's
 * read-only system directories. With a task environment every call runs in a fresh
 * `docker run --rm` container of the pinned image instead (no network, no capabilities,
 * read-only root, the caller's uid), with the workspace mounted at the image's workdir;
 * `cwd` is then that in-container path. Without one the workspace is mounted at /workspace.
 * Both give the same semantics: only the workspace persists between calls, and a call's
 * processes end with it.
 */
export class WorkspaceSandbox {
  readonly kind: "bubblewrap" | "docker";
  readonly cwd: string;
  private readonly prefix: string[];
  private readonly searchBinaries = new Set<string>();
  constructor(
    hostCwd: string,
    private readonly environment?: TaskEnvironment,
    workspaceMount = WORKSPACE_MOUNT,
    spillHostDir?: string,
  ) {
    // A caller can test an unseen path without aliases for paths remembered from training.
    // Keep custom mounts away from the system directories needed by native tools.
    if (workspaceMount !== WORKSPACE_MOUNT && (!workspaceMount.startsWith("/srv/") ||
        posix.normalize(workspaceMount) !== workspaceMount || workspaceMount.includes("\0"))) {
      throw new Error("Custom workspace mount must be a normalized absolute path under /srv/.");
    }
    if (environment && workspaceMount !== WORKSPACE_MOUNT) throw new Error("Container tasks use their image's workdir.");
    this.kind = environment ? "docker" : "bubblewrap";
    this.cwd = environment ? environment.workdir : workspaceMount;
    if (environment) { this.prefix = this.dockerPrefix(hostCwd, environment, spillHostDir); return; }
    this.prefix = ["--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL"];
    // /etc/alternatives holds the targets of Debian alternatives links such as awk, cc and java;
    // the JDK reads its security/config files through /etc/java-*-openjdk. Both are read-only system config.
    const jdkConfig = readdirSync("/etc").filter((name) => /^java-\d+-openjdk$/.test(name)).map((name) => `/etc/${name}`);
    for (const path of ["/usr", "/bin", "/lib", "/lib64", "/etc/alternatives", ...jdkConfig]) {
      if (existsSync(path)) this.prefix.push("--ro-bind", path, path);
    }
    this.prefix.push(
      "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--dir", "/home/sandbox",
      "--dir", "/opt/rwkv-pi/bin", "--ro-bind", process.execPath, "/opt/rwkv-pi/bin/node",
    );
    if (spillHostDir) {
      mkdirSync(resolve(spillHostDir), { recursive: true, mode: 0o700 });
      this.prefix.push("--dir", "/tmp/dsh-spill", "--bind", resolve(spillHostDir), "/tmp/dsh-spill");
    }
    // Search tools run the same rg/fd binaries pi would use, but inside the namespace.
    for (const name of ["rg", "fd"] as const) {
      const binary = hostBinary(name);
      if (binary) { this.prefix.push("--ro-bind", binary, `/opt/rwkv-pi/bin/${name}`); this.searchBinaries.add(name); }
    }
    // Optional opt-in read-only user toolchains (e.g., pytest venv, rustc/cargo, portable JDK/sqlite3)
    // for offline multilingual RL verification inside the same --unshare-all --cap-drop ALL namespace.
    const extraPathDirs: string[] = [];
    const seenRoBinds = new Set<string>(["/usr", "/bin", "/lib", "/lib64", "/etc/alternatives", ...jdkConfig]);
    const extraRoRaw = process.env.RWKV_SANDBOX_EXTRA_RO_BINDS?.trim();
    if (extraRoRaw) {
      for (const raw of extraRoRaw.split(delimiter).map((s) => s.trim()).filter(Boolean)) {
        if (existsSync(raw)) {
          const rp = realpathSync(raw);
          if (!seenRoBinds.has(rp)) {
            seenRoBinds.add(rp);
            this.prefix.push("--ro-bind", rp, rp);
          }
        }
      }
    }
    const extraBinRaw = process.env.RWKV_SANDBOX_EXTRA_BIN_DIRS?.trim();
    if (extraBinRaw) {
      for (const raw of extraBinRaw.split(delimiter).map((s) => s.trim()).filter(Boolean)) {
        if (existsSync(raw)) {
          const rp = realpathSync(raw);
          if (!seenRoBinds.has(rp)) {
            seenRoBinds.add(rp);
            this.prefix.push("--ro-bind", rp, rp);
          }
          extraPathDirs.push(rp);
        }
      }
    }
    const sandboxPath = [...extraPathDirs, "/opt/rwkv-pi/bin", "/usr/local/bin", "/usr/bin", "/bin"].join(":");
    this.prefix.push(
      "--bind", resolve(hostCwd), this.cwd, "--clearenv",
      "--setenv", "HOME", "/home/sandbox", "--setenv", "PATH", sandboxPath,
      "--setenv", "LANG", "C.UTF-8",
    );
    const extraEnvRaw = process.env.RWKV_SANDBOX_EXTRA_ENV?.trim();
    if (extraEnvRaw) {
      const allowedEnvKeys = new Set(["CARGO_HOME", "RUSTUP_HOME", "JAVA_HOME", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE"]);
      for (const entry of extraEnvRaw.split(";").map((s) => s.trim()).filter(Boolean)) {
        const eq = entry.indexOf("=");
        if (eq <= 0) continue;
        const k = entry.slice(0, eq).trim();
        const v = entry.slice(eq + 1);
        if (allowedEnvKeys.has(k)) this.prefix.push("--setenv", k, v);
      }
    }
  }

  private dockerPrefix(hostCwd: string, env: TaskEnvironment, spillHostDir?: string): string[] {
    const prefix = ["run", "--rm", "--init", "-i", "--network", "none", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
      "--read-only", "--tmpfs", "/tmp:rw,exec,size=2g", "--tmpfs", "/home/sandbox:rw,size=256m", "--pids-limit", "1024",
      "--memory", "8g", "--user", `${process.getuid?.() ?? 1000}:${process.getgid?.() ?? 1000}`, "--entrypoint", "",
      "-v", `${dockerHostPath(resolve(hostCwd))}:${env.workdir}`,
      "-v", `${dockerHostPath(process.execPath)}:/opt/rwkv-pi/bin/node:ro`];
    if (spillHostDir) {
      mkdirSync(resolve(spillHostDir), { recursive: true, mode: 0o700 });
      prefix.push("-v", `${dockerHostPath(resolve(spillHostDir))}:/tmp/dsh-spill:rw`);
    }
    for (const name of ["rg", "fd"] as const) {
      const binary = hostBinary(name);
      if (binary) { prefix.push("-v", `${dockerHostPath(binary)}:/opt/rwkv-pi/bin/${name}:ro`); this.searchBinaries.add(name); }
    }
    prefix.push("-e", "HOME=/home/sandbox", "-e", `PATH=/opt/rwkv-pi/bin:${env.path}`, "-e", "LANG=C.UTF-8");
    return prefix;
  }

  /** The launcher argv for one isolated call, and how to end it early. */
  private launch(argv: string[], cwd = this.cwd): { command: string; args: string[]; env: NodeJS.ProcessEnv; kill: () => void } {
    if (!this.environment) return { command: "bwrap", args: [...this.prefix, "--chdir", cwd, "--", ...argv], env: { PATH: "/usr/bin:/bin" }, kill: () => {} };
    // Killing the docker client does not stop its container; stop it by name.
    const name = `rwkv-pi-${randomUUID()}`;
    const kill = () => { spawn("docker", ["kill", name], { stdio: "ignore", detached: true }).on("error", () => {}).unref(); };
    const env = { PATH: "/usr/bin:/bin", ...(process.env.HOME ? { HOME: process.env.HOME } : {}), ...(process.env.DOCKER_HOST ? { DOCKER_HOST: process.env.DOCKER_HOST } : {}) };
    return { command: "docker", args: [...this.prefix, "-w", cwd, "--name", name, this.environment.image, ...argv], env, kill };
  }

  async exec(argv: string[], options: {
    signal?: AbortSignal; timeoutMs?: number; onData?: (data: Buffer) => void; input?: string | Buffer;
  } = {}): Promise<{ exitCode: number; stdout: Buffer; stderr: Buffer }> {
    if (options.signal?.aborted) throw new Error("Sandbox execution aborted.");
    const rawTimeout = options.timeoutMs;
    const timeoutMs = rawTimeout === undefined
      ? 30_000
      : (!Number.isFinite(rawTimeout) || rawTimeout <= 0 ? 30_000 : Math.min(Math.trunc(rawTimeout), 2_147_483_647));
    return new Promise((accept, reject) => {
      const launched = this.launch(argv);
      const child = spawn(launched.command, launched.args, { stdio: "pipe", detached: true, env: launched.env });
      const stdout: Buffer[] = [], stderr: Buffer[] = [];
      let size = 0, failure: Error | undefined, stopped = false, settled = false;
      const finish = (fn: () => void) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        options.signal?.removeEventListener("abort", abort);
        fn();
      };
      const stop = (reason: string) => {
        failure ??= new Error(reason);
        if (stopped) return;
        stopped = true;
        child.stdout.destroy();
        child.stderr.destroy();
        launched.kill();
        if (child.pid) { try { process.kill(-child.pid, "SIGKILL"); } catch { /* Already exited. */ } }
      };
      const abort = () => stop("Sandbox execution aborted.");
      const timer = setTimeout(() => stop("Sandbox command timed out."), timeoutMs);
      options.signal?.addEventListener("abort", abort, { once: true });
      const collect = (target: Buffer[], chunk: Buffer) => {
        if (stopped) return;
        size += chunk.length;
        if (size > 16 * 1024 * 1024) { stop("Sandbox output exceeded 16 MiB."); return; }
        target.push(chunk);
        options.onData?.(chunk);
      };
      child.stdout.on("data", (chunk: Buffer) => collect(stdout, chunk));
      child.stderr.on("data", (chunk: Buffer) => collect(stderr, chunk));
      child.once("error", (error) => { failure = error; finish(() => reject(error)); });
      child.stdin.on("error", () => {});
      child.stdin.end(options.input);
      child.once("close", (code) => {
        finish(() => {
          if (failure) reject(failure);
          else accept({ exitCode: code ?? 137, stdout: Buffer.concat(stdout), stderr: Buffer.concat(stderr) });
        });
      });
    });
  }

  async checked(argv: string[], input?: string | Buffer): Promise<Buffer> {
    const result = await this.exec(argv, { input });
    if (result.exitCode !== 0) throw new Error(result.stderr.toString() || `Sandbox command exited ${result.exitCode}.`);
    return result.stdout;
  }

  async probe(): Promise<void> {
    try { await this.checked(["/opt/rwkv-pi/bin/node", "-e", "process.stdout.write('ready')"]); }
    catch (error) { throw new Error(`${this.kind} isolation unavailable; no fallback to host tools. ${String(error)}`); }
  }

  readFile = (path: string) => this.checked(["/opt/rwkv-pi/bin/node", "-e",
    "process.stdout.write(require('node:fs').readFileSync(process.argv[1]))", path]);
  private access = async (path: string) => { await this.checked(["/opt/rwkv-pi/bin/node", "-e",
    "require('node:fs').accessSync(process.argv[1])", path]); };
  private writeFile = async (path: string, content: string | Buffer) => { await this.checked(["/opt/rwkv-pi/bin/node", "-e",
    "const fs=require('node:fs'); fs.writeFileSync(process.argv[1],fs.readFileSync(0))", path], content); };
  private mkdir = async (path: string) => { await this.checked(["/opt/rwkv-pi/bin/node", "-e",
    "require('node:fs').mkdirSync(process.argv[1],{recursive:true})", path]); };

  /** Start rg/fd inside the namespace; pi passes the command name it resolved on the host. */
  private spawnSearch = (command: string, args: string[], options?: SpawnOptions): Spawned => {
    const name = basename(command) === "fdfind" ? "fd" : basename(command);
    if (!this.searchBinaries.has(name)) throw new Error(`${name} is not available inside the sandbox.`);
    const launched = this.launch([`/opt/rwkv-pi/bin/${name}`, ...args], options?.cwd);
    const child = spawn(launched.command, launched.args, { stdio: ["ignore", "pipe", "pipe"], env: launched.env }) as Spawned;
    let dockerKilled = false;
    const stopContainer = () => {
      if (dockerKilled) return;
      dockerKilled = true;
      launched.kill();
    };
    const origKill = child.kill.bind(child);
    (child as any).kill = (sig?: NodeJS.Signals | number) => {
      stopContainer();
      return origKill(sig);
    };
    child.once("exit", (_code, signal) => { if (signal || child.killed) stopContainer(); });
    return child;
  };

  private isDirectory = async (path: string): Promise<boolean> => {
    const out = await this.checked(["/opt/rwkv-pi/bin/node", "-e",
      "process.stdout.write(String(require('node:fs').statSync(process.argv[1]).isDirectory()))", path]);
    return out.toString() === "true";
  };

  /** One namespace call per listing; entry types are returned for per-call ls stat caching. */
  private readdirWithTypes = async (path: string): Promise<[string, boolean][]> => {
    const out = await this.checked(["/opt/rwkv-pi/bin/node", "-e", `const fs=require('node:fs'),p=require('node:path');
      const d=process.argv[1];process.stdout.write(JSON.stringify(fs.readdirSync(d).map(n=>{let dir=false;
      try{dir=fs.statSync(p.join(d,n)).isDirectory()}catch{}return [n,dir]})))`, path]);
    return JSON.parse(out.toString()) as [string, boolean][];
  };

  private exists = async (path: string): Promise<boolean> => {
    try { await this.access(path); return true; } catch { return false; }
  };

  private listFiles = async (root: string): Promise<string[]> =>
    JSON.parse((await this.checked(["/opt/rwkv-pi/bin/node", "-e", LIST_FILES_SCRIPT, root,
      JSON.stringify(SKIPPED_DIRECTORIES), String(MAX_LISTED_FILES)])).toString()) as string[];

  /** The workspace as the agent sees it, for the recall-tolerant and line-mode tool wrappers. */
  readonly fs: WorkspaceFs = {
    readFile: (path) => this.readFile(path),
    writeFile: async (path, content) => {
      await this.mkdir(posix.dirname(path));
      await this.writeFile(path, content);
    },
    exists: (path) => this.exists(path),
    listFiles: (root) => this.listFiles(root),
  };

  /** Fail closed when the loaded pi ignores the spawn hook (it would search the host instead). */
  async probeSearch(names: readonly PiToolName[]): Promise<void> {
    const needed = names.filter((name): name is "grep" | "find" => name === "grep" || name === "find");
    if (!needed.length) return;
    const dir = mkdtempSync(join(tmpdir(), "rwkv-pi-search-probe-"));
    try {
      writeFileSync(join(dir, "probe.txt"), "needle\n");
      for (const name of needed) {
        if (!this.searchBinaries.has(name === "grep" ? "rg" : "fd")) throw new Error(`${name} requires ${name === "grep" ? "rg" : "fd"} on the host.`);
        let called = false;
        const hook: SpawnHook = {
          spawn: (command, args, options) => {
            called = true;
            return spawn(command, args, { cwd: options?.cwd, stdio: ["ignore", "pipe", "pipe"] }) as Spawned;
          },
        };
        const definition = name === "grep"
          ? createGrepToolDefinition(dir, { operations: { isDirectory: async () => true, ...hook } as never })
          : createFindToolDefinition(dir, { operations: { exists: async () => true, glob: async () => [], ...hook } as never });
        const params = name === "grep" ? { pattern: "needle" } : { pattern: "*.txt" };
        await (definition.execute as (...a: unknown[]) => Promise<unknown>)("probe", params, undefined, undefined, undefined);
        if (!called) throw new Error(`The loaded pi ${name} tool ignores operations.spawn; run with the patched pi source (npm run pi:setup, *:source scripts).`);
      }
    } finally { rmSync(dir, { recursive: true, force: true }); }
  }

  tools(names: readonly PiToolName[] = ["read", "write", "edit", "bash"]): ToolDefinition[] {
    const search: SpawnHook = { spawn: this.spawnSearch };
    const make: Record<PiToolName, () => unknown> = {
      read: () => createReadToolDefinition(this.cwd, { operations: { readFile: this.readFile, access: this.access, detectImageMimeType: async () => null } }),
      write: () => createWriteToolDefinition(this.cwd, { operations: { writeFile: this.writeFile, mkdir: this.mkdir } }),
      edit: () => createEditToolDefinition(this.cwd, { operations: { readFile: this.readFile, writeFile: this.writeFile, access: this.access } }),
      bash: () => createBashToolDefinition(this.cwd, { exposeSessionEnvironment: false, operations: {
        exec: async (command, _cwd, options) => {
          const timeoutSec = options.timeout;
          const timeoutMs = timeoutSec !== undefined && Number.isFinite(timeoutSec) && timeoutSec > 0
            ? Math.min(Math.trunc(timeoutSec * 1000), 2_147_483_647)
            : 60_000;
          return this.exec(["/bin/bash", "--noprofile", "--norc", "-c", command], {
            signal: options.signal, timeoutMs, onData: options.onData,
          });
        },
      } }),
      // spawn is the patched-pi hook (patches/pi); the published 1.10.0 types do not declare it.
      grep: () => createGrepToolDefinition(this.cwd, { operations: {
        isDirectory: this.isDirectory, ...search,
      } as never }),
      find: () => createFindToolDefinition(this.cwd, { operations: { exists: this.exists, glob: async () => [], ...search } as never }),
      ls: () => {
        const base = createLsToolDefinition(this.cwd);
        return {
          ...base,
          execute: async (id: string, args: any, signal?: AbortSignal, onUpdate?: any, ctx?: any) => {
            // Per-call stat cache prevents cross-call staleness and concurrent ls interference.
            const callStatCache = new Map<string, boolean>();
            const scoped = createLsToolDefinition(this.cwd, { operations: {
              exists: this.exists,
              readdir: async (path: string) => {
                const entries = await this.readdirWithTypes(path);
                callStatCache.clear();
                for (const [name, dir] of entries) callStatCache.set(join(path, name), dir);
                return entries.map(([name]) => name);
              },
              stat: async (path: string) => {
                const cached = callStatCache.get(path);
                callStatCache.delete(path);
                const dir = cached ?? await this.isDirectory(path);
                return { isDirectory: () => dir };
              },
            } });
            return (scoped.execute as any)(id, args, signal, onUpdate, ctx);
          },
        };
      },
    };
    for (const name of names) if (!PI_TOOL_NAMES.includes(name)) throw new Error(`Unsupported sandbox tool: ${name}`);
    return PI_TOOL_NAMES.filter((name) => names.includes(name)).map((name) => make[name]()) as unknown as ToolDefinition[];
  }
}
