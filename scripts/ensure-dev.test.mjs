import test from "node:test";
import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { tmpdir } from "node:os";
import { prepare } from "./ensure-dev.mjs";

function write(path, value = {}) {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, JSON.stringify(value));
}

function fixture(t) {
  const root = mkdtempSync(join(tmpdir(), "lumina-predev-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const frontend = join(root, "frontend");
  const calls = [];
  const packages = new Map([[root, "@tauri-apps/cli"], [frontend, "vite"]]);
  for (const [dir, name] of packages) {
    write(join(dir, "package.json"), { devDependencies: { [name]: "^1.0.0" } });
    write(join(dir, "package-lock.json"), { packages: { ["node_modules/" + name]: { version: "1.1.0" } } });
  }
  const run = (exe, args, dir) => {
    calls.push({ exe, args, dir });
    if (exe === "uv") return true;
    assert.equal(exe, process.execPath);
    assert.equal(args[1], "ci");
    write(join(dir, "node_modules", packages.get(dir), "package.json"), { version: "1.1.0" });
    write(join(dir, "node_modules", dir === root ? "@tauri-apps/cli/tauri.js" : ".bin/vite.cmd"));
    return true;
  };
  return { root, frontend, calls, run, env: { npm_execpath: "npm-cli.js" } };
}

test("cold start restores both JS trees and creates a Python lock on first sync", t => {
  const { root, frontend, calls, run, env } = fixture(t);
  prepare(root, run, env);
  assert.deepEqual(calls.map(c => c.dir), [root, frontend, root]);
  assert.equal(calls[2].exe, "uv");
  assert.ok(!calls[2].args.includes("--locked"));
  write(join(root, "backend/uv.lock"));
  calls.length = 0;
  prepare(root, run, env);
  assert.equal(calls.length, 1);
  assert.ok(calls[0].args.includes("--locked"));
});

test("version drift repairs only the affected tree and respects a backend override", t => {
  const { root, frontend, calls, run, env } = fixture(t);
  prepare(root, run, env);
  calls.length = 0;
  write(join(frontend, "node_modules/vite/package.json"), { version: "1.0.0" });
  prepare(root, run, { ...env, GALLERY_DEV_BACKEND_URL: "http://127.0.0.1:8765" });
  assert.deepEqual(calls.map(c => c.dir), [frontend]);
});

test("failed downloads block startup and report every missing component", t => {
  const { root, env } = fixture(t);
  assert.throws(() => prepare(root, () => false, env), /Tauri CLI, React\/Vite, Python backend/);
});

test("a successful exit without package files is not accepted", t => {
  const { root, env } = fixture(t);
  assert.throws(() => prepare(root, () => true, env), /Tauri CLI, React\/Vite/);
});
