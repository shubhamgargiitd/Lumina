import type { ProgressEventPayload } from "../api/types";
import { parseProgressEvent } from "./progressUtils.ts";

export interface SubscribeProgressOptions {
  throttleMs?: number;
  reconnectDelayMs?: number;
  maxReconnectDelayMs?: number;
  onConnectionError?: (willReconnect: boolean) => void;
}

function getTimerApi() {
  if (typeof window !== "undefined" && typeof window.setTimeout === "function") {
    return {
      setTimeout: (fn: () => void, ms: number) => window.setTimeout(fn, ms),
      clearTimeout: (id: unknown) => window.clearTimeout(id as number | undefined),
    };
  }
  return {
    setTimeout: (fn: () => void, ms: number) => globalThis.setTimeout(fn, ms),
    clearTimeout: (id: unknown) =>
      globalThis.clearTimeout(id as ReturnType<typeof setTimeout> | undefined),
  };
}

function rememberBounded(set: Set<string>, id: string, maxEntries = 100) {
  if (set.has(id)) return;
  if (set.size >= maxEntries) {
    const oldest = set.values().next().value;
    if (oldest !== undefined) set.delete(oldest);
  }
  set.add(id);
}

export function subscribeProgress(
  baseUrl: string,
  publish: (p: ProgressEventPayload) => void,
  onFinished: (jobId: string) => void,
  options?: SubscribeProgressOptions
) {
  const timers = getTimerApi();
  const throttleMs = options?.throttleMs ?? 350;
  const initialReconnectDelayMs = options?.reconnectDelayMs ?? 1000;
  const maxReconnectDelayMs = options?.maxReconnectDelayMs ?? 5000;

  let closed = false;
  let last = -Infinity;
  let lastEventTs = -Infinity;
  let timer: unknown;
  let reconnectTimer: unknown;
  let reconnectDelayMs = initialReconnectDelayMs;
  let latest: ProgressEventPayload | undefined;
  let source: EventSource | null = null;

  const finishedJobs = new Set<string>();
  const completedCallbacks = new Set<string>();
  const endpoint = `${baseUrl.replace(/\/+$/, "")}/events/progress`;

  const clearFlushTimer = () => {
    if (timer !== undefined) {
      timers.clearTimeout(timer);
      timer = undefined;
    }
  };

  const clearReconnectTimer = () => {
    if (reconnectTimer !== undefined) {
      timers.clearTimeout(reconnectTimer);
      reconnectTimer = undefined;
    }
  };

  const flush = () => {
    clearFlushTimer();
    if (closed || !latest) return;
    last = Date.now();
    publish(latest);
  };

  const handleMessage = ({ data }: { data: string }) => {
    if (closed) return;
    const event = parseProgressEvent(data);
    if (!event) return;

    const parsedTs = event.timestamp ? Date.parse(event.timestamp) : Number.NaN;
    if (Number.isFinite(parsedTs)) {
      if (lastEventTs !== -Infinity && parsedTs < lastEventTs) {
        return;
      }
      lastEventTs = parsedTs;
    }

    if (event.job_id && finishedJobs.has(event.job_id) && event.state !== "idle") {
      return;
    }

    latest = event;
    const isImmediate =
      event.state === "complete" ||
      event.state === "error" ||
      event.state === "idle";
    const delay = throttleMs - (Date.now() - last);

    if (isImmediate || delay <= 0) {
      flush();
    } else if (timer === undefined) {
      timer = timers.setTimeout(flush, delay);
    }

    if ((event.state === "complete" || event.state === "error") && event.job_id) {
      rememberBounded(finishedJobs, event.job_id);
    }

    if (event.state === "complete" && event.job_id && !completedCallbacks.has(event.job_id)) {
      rememberBounded(completedCallbacks, event.job_id);
      onFinished(event.job_id);
    }
  };

  const connect = () => {
    if (closed) return;
    clearReconnectTimer();
    const nextSource = new EventSource(endpoint, { withCredentials: true });
    source = nextSource;

    nextSource.onopen = () => {
      if (closed || source !== nextSource) return;
      reconnectDelayMs = initialReconnectDelayMs;
    };

    nextSource.onmessage = handleMessage;

    nextSource.onerror = () => {
      if (closed || source !== nextSource) return;
      const readyState = (nextSource as unknown as { readyState?: number }).readyState;
      const closedState =
        typeof EventSource !== "undefined" && typeof EventSource.CLOSED === "number"
          ? EventSource.CLOSED
          : 2;

      if (readyState === closedState) {
        options?.onConnectionError?.(true);
        nextSource.close();
        if (source === nextSource) source = null;
        if (reconnectTimer === undefined) {
          const delay = reconnectDelayMs;
          reconnectDelayMs = Math.min(maxReconnectDelayMs, reconnectDelayMs * 2);
          reconnectTimer = timers.setTimeout(() => {
            reconnectTimer = undefined;
            connect();
          }, delay);
        }
      } else {
        options?.onConnectionError?.(false);
      }
    };
  };

  connect();

  return () => {
    if (closed) return;
    closed = true;
    clearFlushTimer();
    clearReconnectTimer();
    if (source) {
      source.close();
      source = null;
    }
  };
}
