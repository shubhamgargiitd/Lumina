import { useEffect, useState } from "react";
import { fetchHealth, resolveBackendUrl } from "../api/client";
import type { HealthResponse } from "../api/types";

interface BackendStatus {
  baseUrl: string | null;
  health: HealthResponse | null;
  isReady: boolean;
  attempts: number;
  setHealth: (health: HealthResponse) => void;
}

export function useBackendStatus(): BackendStatus {
  const [baseUrl, setBaseUrl] = useState<string | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [isReady, setIsReady] = useState(false);
  const [attempts, setAttempts] = useState(0);

  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;

    async function poll() {
      try {
        const url = await resolveBackendUrl();
        if (cancelled) return;
        setBaseUrl(url);
        const h = await fetchHealth(url);
        if (cancelled) return;
        if (h.status === "ok" && h.db_ready) {
          setHealth(h);
          setIsReady(true);
          return;
        }
      } catch {
        // Keep polling while Python server starts up
      }
      if (!cancelled) {
        setAttempts((n) => n + 1);
        timer = window.setTimeout(poll, 350);
      }
    }

    void poll();
    return () => {
      cancelled = true;
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, []);

  return { baseUrl, health, isReady, attempts, setHealth };
}
