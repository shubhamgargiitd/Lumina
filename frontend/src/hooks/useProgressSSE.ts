import { useEffect, useRef, useState } from "react";
import type { ProgressEventPayload } from "../api/types";
import { subscribeProgress } from "./subscribeProgress";

export function useProgressSSE(baseUrl: string | null, enabled: boolean, onJobFinished: () => void) {
  const [progress, setProgress] = useState<ProgressEventPayload | null>(null);
  const lastCompleted = useRef<string | null>(null);
  const finished = useRef(onJobFinished);
  finished.current = onJobFinished;

  useEffect(() => {
    if (!baseUrl || !enabled) return;
    return subscribeProgress(baseUrl, setProgress, jobId => {
      if (lastCompleted.current !== jobId) {
        lastCompleted.current = jobId;
        finished.current();
      }
    });
  }, [baseUrl, enabled]);
  return progress;
}
