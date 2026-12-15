import type { HealthResponse } from "../api/types";

export type BackendStartupPhase =
  | "resolving"
  | "connecting"
  | "initializing_db"
  | "slow"
  | "stalled"
  | "ready";

export interface HealthPollSnapshot {
  baseUrl: string | null;
  health: HealthResponse | null;
  isReady: boolean;
  attempts: number;
  phase: BackendStartupPhase;
  error: string | null;
  timedOut: boolean;
}

export interface TimerLike {
  setTimeout: (fn: () => void, ms: number) => unknown;
  clearTimeout: (id: unknown) => void;
}

export interface BackendStatusPollerOptions {
  resolveUrl: (signal: AbortSignal) => Promise<string>;
  checkHealth: (baseUrl: string, signal: AbortSignal) => Promise<HealthResponse>;
  onUpdate: (snapshot: HealthPollSnapshot) => void;
  resolveTimeoutMs?: number;
  healthTimeoutMs?: number;
  baseDelayMs?: number;
  slowDelayMs?: number;
  maxDelayMs?: number;
  timers?: TimerLike;
}

export interface BackendStatusPoller {
  start: () => void;
  stop: () => void;
  retryNow: () => void;
  nudge: () => void;
}

function defaultTimers(): TimerLike {
  if (typeof window !== "undefined" && typeof window.setTimeout === "function") {
    return {
      setTimeout: (fn, ms) => window.setTimeout(fn, ms),
      clearTimeout: (id) => window.clearTimeout(id as number | undefined),
    };
  }
  return {
    setTimeout: (fn, ms) => globalThis.setTimeout(fn, ms),
    clearTimeout: (id) => globalThis.clearTimeout(id as ReturnType<typeof setTimeout> | undefined),
  };
}

class AttemptTimeoutError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "TimeoutError";
  }
}

export function isTimeoutError(err: unknown): boolean {
  return err instanceof Error && (err.name === "TimeoutError" || /timed?\s*out/i.test(err.message));
}

export function deriveStartupPhase(
  attempts: number,
  baseUrl: string | null,
  health: HealthResponse | null,
  isReady: boolean
): BackendStartupPhase {
  if (isReady) return "ready";
  if (health && health.status === "ok" && !health.db_ready) return "initializing_db";
  if (attempts >= 12) return "stalled";
  if (attempts >= 5) return "slow";
  return baseUrl ? "connecting" : "resolving";
}

function getRetryDelayMs(
  attempts: number,
  baseDelayMs: number,
  slowDelayMs: number,
  maxDelayMs: number
): number {
  if (attempts < 6) return baseDelayMs;
  if (attempts < 15) return slowDelayMs;
  return maxDelayMs;
}

async function runWithTimeout<T>(
  operation: (signal: AbortSignal) => Promise<T>,
  timeoutMs: number,
  timeoutMessage: string,
  timers: TimerLike,
  controller: AbortController
): Promise<T> {
  let timeoutId: unknown;
  let onAbort: (() => void) | undefined;
  try {
    return await Promise.race([
      operation(controller.signal),
      new Promise<T>((_, reject) => {
        onAbort = () => {
          reject(
            controller.signal.reason instanceof Error
              ? controller.signal.reason
              : new Error("Aborted")
          );
        };
        if (controller.signal.aborted) {
          onAbort();
          return;
        }
        controller.signal.addEventListener("abort", onAbort, { once: true });
        timeoutId = timers.setTimeout(() => {
          const err = new AttemptTimeoutError(timeoutMessage);
          controller.abort(err);
          reject(err);
        }, timeoutMs);
      }),
    ]);
  } finally {
    if (onAbort) {
      controller.signal.removeEventListener("abort", onAbort);
    }
    if (timeoutId !== undefined) {
      timers.clearTimeout(timeoutId);
    }
  }
}

export function createBackendStatusPoller(
  options: BackendStatusPollerOptions
): BackendStatusPoller {
  const timers = options.timers ?? defaultTimers();
  const resolveTimeoutMs = options.resolveTimeoutMs ?? 2500;
  const healthTimeoutMs = options.healthTimeoutMs ?? 2500;
  const baseDelayMs = options.baseDelayMs ?? 350;
  const slowDelayMs = options.slowDelayMs ?? 750;
  const maxDelayMs = options.maxDelayMs ?? 1500;

  let stopped = false;
  let started = false;
  let inFlight = false;
  let generation = 0;
  let retryTimer: unknown;
  let activeController: AbortController | null = null;

  let state: HealthPollSnapshot = {
    baseUrl: null,
    health: null,
    isReady: false,
    attempts: 0,
    phase: "resolving",
    error: null,
    timedOut: false,
  };

  function emit(patch: Partial<HealthPollSnapshot>) {
    if (stopped) return;
    state = { ...state, ...patch };
    options.onUpdate(state);
  }

  function clearRetryTimer() {
    if (retryTimer !== undefined) {
      timers.clearTimeout(retryTimer);
      retryTimer = undefined;
    }
  }

  function scheduleNext(delayMs: number) {
    if (stopped || state.isReady) return;
    clearRetryTimer();
    retryTimer = timers.setTimeout(() => {
      retryTimer = undefined;
      void pollOnce();
    }, delayMs);
  }

  async function pollOnce() {
    if (stopped || state.isReady || inFlight) return;
    inFlight = true;
    const myGen = ++generation;
    const controller = new AbortController();
    activeController = controller;

    let nextBaseUrl = state.baseUrl;
    let nextHealth: HealthResponse | null = state.health;
    let nextError: string | null = null;
    let nextTimedOut = false;

    try {
      const url = await runWithTimeout(
        options.resolveUrl,
        resolveTimeoutMs,
        "Timed out locating local backend",
        timers,
        controller
      );
      if (stopped || myGen !== generation) return;

      nextBaseUrl = url;
      if (url !== state.baseUrl) {
        emit({
          baseUrl: url,
          phase: deriveStartupPhase(state.attempts, url, state.health, false),
        });
      }

      const h = await runWithTimeout(
        (signal) => options.checkHealth(url, signal),
        healthTimeoutMs,
        "Health check timed out",
        timers,
        controller
      );
      if (stopped || myGen !== generation) return;

      if (h && typeof h === "object" && h.status === "ok" && h.db_ready) {
        inFlight = false;
        activeController = null;
        emit({
          baseUrl: url,
          health: h,
          isReady: true,
          phase: "ready",
          error: null,
          timedOut: false,
        });
        return;
      }

      if (h && typeof h === "object" && h.status === "ok") {
        nextHealth = h;
      } else {
        nextError = "Backend reported an unready status";
      }
    } catch (err) {
      if (stopped || myGen !== generation) return;
      nextTimedOut = isTimeoutError(err);
      nextError = err instanceof Error && err.message ? err.message : "Backend unreachable";
    } finally {
      if (myGen === generation) {
        inFlight = false;
        activeController = null;
      }
    }

    if (stopped || myGen !== generation || state.isReady) return;

    const nextAttempts = state.attempts + 1;
    const nextPhase = deriveStartupPhase(nextAttempts, nextBaseUrl, nextHealth, false);
    emit({
      baseUrl: nextBaseUrl,
      health: nextHealth,
      attempts: nextAttempts,
      phase: nextPhase,
      error: nextError,
      timedOut: nextTimedOut,
    });
    scheduleNext(getRetryDelayMs(nextAttempts, baseDelayMs, slowDelayMs, maxDelayMs));
  }

  return {
    start() {
      if (started || stopped) return;
      started = true;
      void pollOnce();
    },
    stop() {
      if (stopped) return;
      stopped = true;
      generation += 1;
      clearRetryTimer();
      if (activeController) {
        activeController.abort();
        activeController = null;
      }
      inFlight = false;
    },
    retryNow() {
      if (stopped || state.isReady) return;
      clearRetryTimer();
      if (activeController) {
        generation += 1;
        activeController.abort();
        activeController = null;
        inFlight = false;
      }
      void pollOnce();
    },
    nudge() {
      if (stopped || state.isReady || inFlight) return;
      clearRetryTimer();
      void pollOnce();
    },
  };
}
