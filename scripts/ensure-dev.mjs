// npm runs this before starting the source-only Tauri development server.
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const readJson = path => JSON.parse(readFileSync(path, "utf8"));

export function needsInstall(dir, entry) {
  if (!existsSync(join(dir, "node_modules", entry))) return true;
  const manifest = readJson(join(dir, "package.json"));
  const lock = readJson(join(dir, "package-lock.json"));
  return Object.keys({ ...manifest.dependencies, ...manifest.devDependencies }).some(name => {
    const path = join(dir, "node_modules", name, "package.json");
    return !existsSync(path) || readJson(path).version !== lock.packages["node_modules/" + name]?.version;
  });
}

export function prepare(dir, run, env) {
  const failures = [];
  for (const [name, cwd, entry] of [
    ["Tauri CLI", dir, "@tauri-apps/cli/tauri.js"],
    ["React/Vite", join(dir, "frontend"), ".bin/vite.cmd"],
  ]) {
    if (!needsInstall(cwd, entry)) continue;
    console.log("Restoring " + name + " from package-lock.json");
    if (!run(process.execPath, [env.npm_execpath, "ci", "--include=dev", "--no-audit", "--prefer-offline"], cwd)
        || needsInstall(cwd, entry)) failures.push(name);
  }
  if (!env.GALLERY_DEV_BACKEND_URL?.trim()) {
    const args = ["sync", "--project", "backend", "--python", "3.12", "--all-extras"];
    if (existsSync(join(dir, "backend/uv.lock"))) args.push("--locked");
    if (!run("uv", args, dir)) failures.push("Python backend");
  }
  if (failures.length) {
    throw new Error("Development dependencies unavailable: " + failures.join(", ") +
      ". Check the package manager errors above, then retry npm run dev.");
  }
}

if (resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const cache = join(root, "backend/build/cache");
  const temp = join(cache, "temp");
  mkdirSync(temp, { recursive: true });
  const env = {
    ...process.env,
    TEMP: temp, TMP: temp,
    UV_PROJECT_ENVIRONMENT: join(root, "backend/.venv"),
    UV_CACHE_DIR: join(cache, "uv"),
    npm_config_cache: join(cache, "npm"),
  };
  try {
    prepare(root, (exe, args, cwd) => {
      const result = spawnSync(exe, args, { cwd, env, stdio: "inherit" });
      if (result.error) console.error(result.error.message);
      return result.status === 0;
    }, env);
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}
