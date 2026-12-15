import { useEffect, useRef, useState } from "react";
import type { ProgressEventPayload } from "../api/types";
import { subscribeProgress } from "./subscribeProgress";

export function useProgressSSE(
  baseUrl: string | null,
  enabled: boolean,
  onJobFinished: () => void
) {
  const [progress, setProgress] = useState<ProgressEventPayload | null>(null);
  const completedJobIds = useRef<Set<string>>(new Set());
  const finished = useRef(onJobFinished);
  finished.current = onJobFinished;

  useEffect(() => {
    completedJobIds.current.clear();
  }, [baseUrl]);

  useEffect(() => {
    if (!baseUrl || !enabled) {
      setProgress(null);
      return;
    }

    let active = true;
    const stop = subscribeProgress(
      baseUrl,
      (payload) => {
        if (active) setProgress(payload);
      },
      (jobId) => {
        if (!active) return;
        if (!completedJobIds.current.has(jobId)) {
          if (completedJobIds.current.size >= 100) {
            const oldest = completedJobIds.current.values().next().value;
            if (oldest !== undefined) completedJobIds.current.delete(oldest);
          }
          completedJobIds.current.add(jobId);
          finished.current();
        }
      }
    );

    return () => {
      active = false;
      stop();
      setProgress(null);
    };
  }, [baseUrl, enabled]);

  return progress;
}
