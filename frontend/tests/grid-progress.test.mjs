import assert from "node:assert/strict";
import test from "node:test";
import { gridLayout, observeGridWidth } from "../src/components/gridLayout.ts";
import { createBackendStatusPoller } from "../src/hooks/backendStatusPoller.ts";
import {
  deriveProgressDisplay,
  isAbortError,
  parseProgressEvent,
  resolveStageRefreshTargets,
} from "../src/hooks/progressUtils.ts";
import { subscribeProgress } from "../src/hooks/subscribeProgress.ts";

function withGlobals(t, overrides) {
  const prev = new Map();
  for (const [key, val] of Object.entries(overrides)) {
    prev.set(key, Object.getOwnPropertyDescriptor(globalThis, key));
    globalThis[key] = val;
  }
  t.after(() => {
    for (const [key, desc] of prev.entries()) {
      if (desc) Object.defineProperty(globalThis, key, desc);
      else delete globalThis[key];
    }
  });
}

test("columns fill the viewport, including one-column widths", () => {
  for (const [width,count] of [[248,1],[510,2],[1010,4],[1450,6]]) {
    const {columns,tileSize,gap} = gridLayout(width);
    assert.equal(columns,count);
    assert.equal(tileSize*columns + gap*(columns-1) + 48,width);
  }
});

test("measure the mounted scroller immediately, then resize and disconnect", (t) => {
  let resize, observed, disconnected=false;
  withGlobals(t, {
    ResizeObserver: class {
      constructor(fn) { resize=fn; }
      observe(el) { observed=el; }
      disconnect() { disconnected=true; }
    },
  });
  const el={clientWidth:510}, widths=[];
  const stop=observeGridWidth(el,w=>widths.push(w));
  assert.equal(observed,el);
  el.clientWidth=1010; resize();
  assert.deepEqual(widths,[510,1010]);
  stop();
  assert.ok(disconnected);
});

test("progress burst coalesces and completion cancels the stale update", (t) => {
  let source, pending, closed=false;
  withGlobals(t, {
    EventSource: class {
      constructor(url) { assert.equal(url,"http://localhost/events/progress"); source=this; }
      close() { closed=true; }
    },
    window: {setTimeout(fn){pending=fn;return 1},clearTimeout(){pending=undefined}},
  });
  const states=[], completed=[];
  const stop=subscribeProgress("http://localhost",p=>states.push(p.state),id=>completed.push(id));
  const emit=state=>source.onmessage({data:JSON.stringify({state,job_id:"j"})});
  for(let i=0;i<100;i++) emit("running");
  assert.deepEqual(states,["running"]); assert.equal(typeof pending,"function");
  emit("complete"); assert.deepEqual(completed,["j"]);
  assert.equal(pending,undefined); assert.deepEqual(states,["running","complete"]);
  stop(); assert.ok(closed);
});

test("subscribeProgress deduplicates completions and drops stale SSE replays", (t) => {
  let source;
  const scheduled = new Map();
  let nextId = 1;
  withGlobals(t, {
    EventSource: class {
      constructor(url) {
        assert.equal(url, "http://127.0.0.1:8765/events/progress");
        source = this;
      }
      close() {}
    },
    window: {
      setTimeout(fn) {
        const id = nextId++;
        scheduled.set(id, fn);
        return id;
      },
      clearTimeout(id) {
        scheduled.delete(id);
      },
    },
  });

  const published = [];
  const completed = [];
  const stop = subscribeProgress(
    "http://127.0.0.1:8765/",
    (p) => published.push(`${p.job_id}:${p.state}:${p.stage}`),
    (id) => completed.push(id)
  );

  // Newer timestamp accepted, older out-of-order timestamp dropped
  source.onmessage({
    data: JSON.stringify({
      state: "running",
      stage: "ingesting",
      job_id: "job_1",
      timestamp: "2026-12-15T10:00:05Z",
    }),
  });
  source.onmessage({
    data: JSON.stringify({
      state: "running",
      stage: "scanning",
      job_id: "job_1",
      timestamp: "2026-12-15T10:00:01Z",
    }),
  });
  // Flush any pending throttle timer
  for (const fn of [...scheduled.values()]) fn();
  assert.deepEqual(published, ["job_1:running:ingesting"]);

  // Complete once, then replay complete and stale running for job_1
  source.onmessage({
    data: JSON.stringify({
      state: "complete",
      stage: "complete",
      job_id: "job_1",
      timestamp: "2026-12-15T10:00:06Z",
    }),
  });
  source.onmessage({
    data: JSON.stringify({
      state: "complete",
      stage: "complete",
      job_id: "job_1",
      timestamp: "2026-12-15T10:00:06Z",
    }),
  });
  source.onmessage({
    data: JSON.stringify({
      state: "running",
      stage: "faces",
      job_id: "job_1",
      timestamp: "2026-12-15T10:00:07Z",
    }),
  });

  assert.deepEqual(completed, ["job_1"]);
  assert.deepEqual(published, ["job_1:running:ingesting", "job_1:complete:complete"]);

  // New job still works, and idle cancels pending throttled running update
  source.onmessage({
    data: JSON.stringify({
      state: "running",
      stage: "scanning",
      job_id: "job_2",
      timestamp: "2026-12-15T10:00:08Z",
    }),
  });
  source.onmessage({
    data: JSON.stringify({
      state: "running",
      stage: "ingesting",
      job_id: "job_2",
      timestamp: "2026-12-15T10:00:09Z",
    }),
  });
  source.onmessage({
    data: JSON.stringify({
      state: "idle",
      stage: "idle",
      job_id: null,
      timestamp: "2026-12-15T10:00:10Z",
    }),
  });
  assert.equal(scheduled.size, 0);
  assert.equal(published.at(-1), "null:idle:idle");

  // Stop prevents late events or callbacks
  stop();
  source.onmessage({
    data: JSON.stringify({
      state: "complete",
      stage: "complete",
      job_id: "job_3",
      timestamp: "2026-12-15T10:00:11Z",
    }),
  });
  assert.deepEqual(completed, ["job_1"]);
});

test("subscribeProgress reconnects when EventSource closes on error and cleans up on stop", (t) => {
  const sources = [];
  const timers = [];
  withGlobals(t, {
    EventSource: class {
      static CLOSED = 2;
      constructor(url) {
        this.url = url;
        this.readyState = 1;
        this.closed = false;
        sources.push(this);
      }
      close() {
        this.closed = true;
        this.readyState = 2;
      }
    },
    window: {
      setTimeout(fn, ms) {
        const entry = { fn, ms, cleared: false };
        timers.push(entry);
        return entry;
      },
      clearTimeout(entry) {
        if (entry) entry.cleared = true;
      },
    },
  });

  const states = [];
  const connErrors = [];
  const stop = subscribeProgress(
    "http://localhost",
    (p) => states.push(p.state),
    () => {},
    {
      reconnectDelayMs: 500,
      maxReconnectDelayMs: 2000,
      onConnectionError: (willReconnect) => connErrors.push(willReconnect),
    }
  );

  assert.equal(sources.length, 1);
  // Simulate permanent EventSource close error
  sources[0].readyState = 2;
  sources[0].onerror();
  assert.equal(sources[0].closed, true);
  assert.deepEqual(connErrors, [true]);
  assert.equal(timers.length, 1);
  assert.equal(timers[0].ms, 500);

  // Trigger reconnect
  timers[0].fn();
  assert.equal(sources.length, 2);
  sources[1].onopen();
  sources[1].onmessage({
    data: JSON.stringify({ state: "running", job_id: "job_rec", total: 4, current: 2 }),
  });
  assert.deepEqual(states, ["running"]);

  // Stop closes active source and cancels any pending reconnect
  sources[1].readyState = 2;
  sources[1].onerror();
  assert.equal(timers.length, 2);
  assert.equal(timers[1].ms, 500); // reset by onopen
  stop();
  assert.equal(timers[1].cleared, true);
});

test("progressUtils handles indeterminate progress, partial stats, and error dismissal keys", () => {
  // Partial event without stats/percent/total
  const parsedIndeterminate = parseProgressEvent(
    JSON.stringify({ state: "running", job_id: "j1", stage: "grouping", total: 0, stats: {} })
  );
  assert.ok(parsedIndeterminate);
  const dispIndeterminate = deriveProgressDisplay(parsedIndeterminate);
  assert.ok(dispIndeterminate);
  assert.equal(dispIndeterminate.isIndeterminate, true);
  assert.equal(dispIndeterminate.percent, null);
  assert.equal(dispIndeterminate.stats.new_photos, 0);
  assert.equal(dispIndeterminate.stats.skipped_photos, 0);

  // Corrupt NaN percent with positive total still falls back to indeterminate cleanly
  const dispNan = deriveProgressDisplay({
    job_id: "j1",
    state: "running",
    stage: "ingesting",
    message: "Working",
    current: 1,
    total: 5,
    percent: Number.NaN,
    stats: { new_photos: 1, skipped_photos: 0, removed_photos: 0, errors: 0, faces_detected: 0 },
    timestamp: "",
  });
  assert.equal(dispNan.isIndeterminate, true);
  assert.equal(dispNan.percent, null);

  // Determinate progress clamps bounds
  const dispDet = deriveProgressDisplay({
    job_id: "j2",
    state: "running",
    stage: "scenes",
    message: "Categorizing",
    current: 5,
    total: 10,
    percent: 140,
    stats: { new_photos: 5, skipped_photos: 2, removed_photos: 0, errors: 0, faces_detected: 3 },
    timestamp: "",
  });
  assert.equal(dispDet.isIndeterminate, false);
  assert.equal(dispDet.percent, 100);
  assert.equal(dispDet.barWidthPercent, 100);

  // Error with null job_id gets fallback message and non-null dismissKey
  const dispErr = deriveProgressDisplay({
    job_id: null,
    state: "error",
    stage: "error",
    message: "   ",
    current: 0,
    total: 0,
    percent: 0,
    stats: { new_photos: 0, skipped_photos: 0, removed_photos: 0, errors: 2, faces_detected: 0 },
    timestamp: "2026-12-15T10:00:00Z",
  });
  assert.equal(dispErr.isError, true);
  assert.ok(dispErr.message.length > 0);
  assert.ok(dispErr.dismissKey.startsWith("error:anon:"));
  assert.equal(dispErr.stats.errors, 2);

  // Idle is hidden
  assert.equal(
    deriveProgressDisplay(
      parseProgressEvent(JSON.stringify({ state: "idle", stage: "idle", job_id: null }))
    ),
    null
  );
});

test("backendStatusPoller aborts hung health checks, times out cleanly, and recovers automatically", async () => {
  const snapshots = [];
  const abortedSignals = [];
  let healthCalls = 0;

  const poller = createBackendStatusPoller({
    resolveTimeoutMs: 40,
    healthTimeoutMs: 40,
    baseDelayMs: 15,
    slowDelayMs: 20,
    maxDelayMs: 25,
    resolveUrl: async () => "http://127.0.0.1:8765",
    checkHealth: (url, signal) => {
      assert.equal(url, "http://127.0.0.1:8765");
      healthCalls += 1;
      if (healthCalls === 1) {
        // Hung socket: never resolves
        signal.addEventListener("abort", () => abortedSignals.push("hung-aborted"), { once: true });
        return new Promise(() => {});
      }
      if (healthCalls === 2) {
        // Server reachable but DB still initializing
        return Promise.resolve({
          status: "ok",
          version: "0.1.0",
          db_ready: false,
          gpu_available: false,
          device_name: "CPU",
          active_job: null,
        });
      }
      return Promise.resolve({
        status: "ok",
        version: "0.1.0",
        db_ready: true,
        gpu_available: false,
        device_name: "CPU",
        active_job: null,
      });
    },
    onUpdate: (s) => snapshots.push(s),
  });

  poller.start();
  await new Promise((resolve) => setTimeout(resolve, 250));
  poller.stop();

  assert.deepEqual(abortedSignals, ["hung-aborted"]);
  assert.ok(snapshots.some((s) => s.timedOut === true && s.attempts === 1));
  assert.ok(snapshots.some((s) => s.phase === "initializing_db" && s.isReady === false));
  const last = snapshots.at(-1);
  assert.equal(last.isReady, true);
  assert.equal(last.phase, "ready");
  assert.equal(last.health.db_ready, true);
});

test("backendStatusPoller manual retry aborts hung attempt and stop prevents late updates", async () => {
  const snapshots = [];
  let attempt = 0;
  let abortedCount = 0;

  const poller = createBackendStatusPoller({
    resolveTimeoutMs: 5000,
    healthTimeoutMs: 5000,
    baseDelayMs: 5000,
    resolveUrl: async () => "http://127.0.0.1:8765",
    checkHealth: (_url, signal) => {
      attempt += 1;
      signal.addEventListener("abort", () => {
        abortedCount += 1;
      });
      if (attempt === 1) {
        // Hung on first attempt
        return new Promise(() => {});
      }
      return Promise.resolve({
        status: "ok",
        version: "0.1.0",
        db_ready: true,
        gpu_available: false,
        device_name: "CPU",
        active_job: null,
      });
    },
    onUpdate: (s) => snapshots.push(s),
  });

  poller.start();
  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.equal(attempt, 1);

  // Manual retry aborts hung attempt 1 and immediately recovers on attempt 2
  poller.retryNow();
  await new Promise((resolve) => setTimeout(resolve, 30));
  poller.stop();
  assert.equal(abortedCount, 1);
  assert.equal(snapshots.at(-1).isReady, true);

  // Stopping a fresh poller while hung cleans up without leaving dangling updates
  const afterStopSnapshots = [];
  let lateResolve;
  const poller2 = createBackendStatusPoller({
    resolveTimeoutMs: 5000,
    healthTimeoutMs: 5000,
    resolveUrl: async () => "http://127.0.0.1:8765",
    checkHealth: () => new Promise((resolve) => { lateResolve = resolve; }),
    onUpdate: (s) => afterStopSnapshots.push(s),
  });
  poller2.start();
  await new Promise((resolve) => setTimeout(resolve, 10));
  const countBeforeStop = afterStopSnapshots.length;
  poller2.stop();
  lateResolve({ status: "ok", version: "0.1.0", db_ready: true, gpu_available: false, device_name: "CPU", active_job: null });
  await new Promise((resolve) => setTimeout(resolve, 10));
  assert.equal(afterStopSnapshots.length, countBeforeStop);
});

test("resolveStageRefreshTargets invalidates only affected slices per stage transition", () => {
  assert.equal(resolveStageRefreshTargets(undefined, undefined), null);
  assert.equal(resolveStageRefreshTargets("ingesting", undefined), null);
  assert.equal(resolveStageRefreshTargets("grouping", "grouping"), null);
  assert.deepEqual(resolveStageRefreshTargets("grouping", "ingesting"), {
    stats: true,
    folders: true,
    grid: true,
  });
  assert.deepEqual(resolveStageRefreshTargets("faces", "grouping"), {
    stats: true,
    grid: true,
  });
  assert.deepEqual(resolveStageRefreshTargets("locations", "faces"), {
    stats: true,
    people: true,
  });
  assert.deepEqual(resolveStageRefreshTargets("scenes", "locations"), {
    stats: true,
    trips: true,
  });
  assert.deepEqual(resolveStageRefreshTargets("error", "faces"), {
    stats: true,
    folders: true,
  });
  assert.equal(isAbortError(Object.assign(new Error("aborted"), { name: "AbortError" })), true);
  assert.equal(isAbortError(new Error("other")), false);
  assert.equal(isAbortError(null), false);
});
