import { useCallback, useEffect, useRef, useState } from "react";
import { establishBackendSession, resolveBackendConnection } from "../api/client";
import type { HealthResponse } from "../api/types";
import {
  createBackendStatusPoller,
  type BackendStartupPhase,
  type BackendStatusPoller,
  type HealthPollSnapshot,
} from "./backendStatusPoller";

export const RETRY_BACKEND_EVENT = "lumina:retry-backend";

export interface BackendStatus {
  baseUrl: string | null;
  health: HealthResponse | null;
  isReady: boolean;
  attempts: number;
  setHealth: (health: HealthResponse) => void;
  phase: BackendStartupPhase;
  error: string | null;
  timedOut: boolean;
  retry: () => void;
}

const INITIAL_SNAPSHOT: HealthPollSnapshot = {
  baseUrl: null,
  health: null,
  isReady: false,
  attempts: 0,
  phase: "resolving",
  error: null,
  timedOut: false,
};

async function fetchHealthWithSignal(
  baseUrl: string,
  signal: AbortSignal
): Promise<HealthResponse> {
  const res = await fetch(`${baseUrl}/health`, {
    signal,
    cache: "no-store",
  });
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    let message = text || `Health check failed (HTTP ${res.status})`;
    if (text) {
      try {
        const parsed = JSON.parse(text) as { detail?: string | { message?: string } };
        if (typeof parsed.detail === "string") {
          message = parsed.detail;
        } else if (parsed.detail && typeof parsed.detail.message === "string") {
          message = parsed.detail.message;
        }
      } catch {
        // Keep raw message when response is not JSON
      }
    }
    throw new Error(message);
  }
  const health = (await res.json()) as HealthResponse;
  if (health && typeof health === "object" && health.status === "ok" && health.db_ready) {
    await establishBackendSession(baseUrl, signal);
  }
  return health;
}

export function useBackendStatus(): BackendStatus {
  const [snapshot, setSnapshot] = useState<HealthPollSnapshot>(INITIAL_SNAPSHOT);
  const pollerRef = useRef<BackendStatusPoller | null>(null);

  const setHealth = useCallback((health: HealthResponse) => {
    setSnapshot((prev) => ({ ...prev, health }));
  }, []);

  const retry = useCallback(() => {
    pollerRef.current?.retryNow();
  }, []);

  useEffect(() => {
    let active = true;
    const poller = createBackendStatusPoller({
      resolveUrl: async () => (await resolveBackendConnection()).url,
      checkHealth: fetchHealthWithSignal,
      onUpdate: (next) => {
        if (active) setSnapshot(next);
      },
    });
    pollerRef.current = poller;
    poller.start();

    const handleNudge = () => {
      poller.nudge();
    };
    const handleRetry = () => {
      poller.retryNow();
    };

    if (typeof window !== "undefined") {
      window.addEventListener("online", handleNudge);
      window.addEventListener("focus", handleNudge);
      window.addEventListener(RETRY_BACKEND_EVENT, handleRetry);
    }

    return () => {
      active = false;
      poller.stop();
      if (pollerRef.current === poller) {
        pollerRef.current = null;
      }
      if (typeof window !== "undefined") {
        window.removeEventListener("online", handleNudge);
        window.removeEventListener("focus", handleNudge);
        window.removeEventListener(RETRY_BACKEND_EVENT, handleRetry);
      }
    };
  }, []);

  return {
    baseUrl: snapshot.baseUrl,
    health: snapshot.health,
    isReady: snapshot.isReady,
    attempts: snapshot.attempts,
    setHealth,
    phase: snapshot.phase,
    error: snapshot.error,
    timedOut: snapshot.timedOut,
    retry,
  };
}
