// Run the self-testing bundle with real animation frames and a fresh offline Chromium profile.
// The debugging port is loopback-only, selected by the child and used only to read test results.
import { spawn, execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { setTimeout as delay } from "node:timers/promises";
import { once } from "node:events";

const browser = [
  process.env.LUMINA_TEST_BROWSER,
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
  "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
].find(p => p && existsSync(p));
if (!browser) throw Error("Set LUMINA_TEST_BROWSER to a Chromium executable.");
const root = await mkdtemp(join(tmpdir(), "lumina-ui-"));
const profile = join(root, "profile");
const file = join(root, "fixture.html");
const capture = process.argv[2] && resolve(process.argv[2]);
const pending = new Map();
const exceptions = [];
let socket, processHandle, sequence = 0;

function send(method, params = {}, sessionId) {
  const id = ++sequence;
  return new Promise((resolve, reject) => {
    const expiry = setTimeout(() => { pending.delete(id); reject(Error(method + " timed out")); }, 10000);
    pending.set(id, message => {
      clearTimeout(expiry);
      if (message.error) reject(Error(message.error.message));
      else resolve(message.result);
    });
    socket.send(JSON.stringify({ method, params, id, sessionId }));
  });
}

try {
  execFileSync(process.execPath, ["frontend/tests/browser-smoke.mjs", "frontend/dist", file], { windowsHide:true });
  processHandle = spawn(browser, ["--headless", "--disable-background-networking", "--no-first-run",
    "--disable-extensions", "--disable-sync", "--no-default-browser-check", "--remote-debugging-port=0",
    "--user-data-dir=" + profile, "--window-size=1460,930", "about:blank"],
    { windowsHide:true, stdio:"ignore" });
  let endpoint;
  for (let i=0; i<150 && !endpoint; i++) {
    try {
      const [port, path] = (await readFile(join(profile, "DevToolsActivePort"), "utf8")).trim().split(/\r?\n/);
      if (port && path) endpoint = "ws://127.0.0.1:" + port + path;
    } catch { await delay(100); }
  }
  if (!endpoint) throw Error("Fresh browser failed to start");
  socket = new WebSocket(endpoint);
  await once(socket, "open");
  socket.addEventListener("message", event => {
    const message = JSON.parse(event.data);
    if (message.method === "Runtime.exceptionThrown") exceptions.push(message.params.exceptionDetails.text);
    if (!pending.has(message.id)) return;
    pending.get(message.id)(message);
    pending.delete(message.id);
  });
  const {targetId} = await send("Target.createTarget", { url:"about:blank" });
  const {sessionId} = await send("Target.attachToTarget", { targetId, flatten:true });
  const page = (method, params) => send(method, params, sessionId);
  await page("Runtime.enable");
  await page("Page.navigate", { url:pathToFileURL(file).href });
  let result = "";
  for (let i=0; i<600 && !/^(PASS|FAIL)/.test(result); i++) {
    await delay(100);
    result = (await page("Runtime.evaluate", {
      expression:'document.getElementById("result")?.textContent', returnByValue:true,
    })).result.value || "";
  }
  if (capture) {
    const {data} = await page("Page.captureScreenshot", {format:"png"});
    await writeFile(capture, Buffer.from(data, "base64"));
  }
  console.log(result || "Fixture timed out");
  if (exceptions.length) console.error(exceptions);
  if (!result.startsWith("PASS") || exceptions.length) process.exitCode = 1;
} finally {
  if (socket?.readyState === WebSocket.OPEN) await send("Browser.close").catch(() => {});
  socket?.close();
  if (processHandle && processHandle.exitCode === null) {
    await Promise.race([once(processHandle, "exit"), delay(3000)]);
    if (processHandle.exitCode === null) processHandle.kill();
  }
  await rm(root, { recursive:true, force:true, maxRetries:5, retryDelay:300 });
}
