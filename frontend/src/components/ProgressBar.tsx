import { useEffect, useState } from "react";
import { AlertCircle, CheckCircle2, Loader2, X } from "lucide-react";
import type { ProgressEventPayload } from "../api/types";

interface ProgressBarProps {
  progress: ProgressEventPayload | null;
}

const STAGE_LABELS: Record<string, string> = {
  scanning: "Scanning folders",
  grouping: "Grouping similar photos",
  ingesting: "Indexing & Thumbnails",
  faces: "Detecting & Grouping Faces",
  locations: "Clustering Trips",
  scenes: "Analyzing Scenes",
  complete: "Indexing Complete",
  error: "Indexing Error",
};

export function ProgressBar({ progress }: ProgressBarProps) {
  const [dismissedJobId, setDismissedJobId] = useState<string | null>(null);

  useEffect(() => {
    if (!progress || progress.state !== "complete" || !progress.job_id) return;
    const jobId = progress.job_id;
    const timer = window.setTimeout(() => setDismissedJobId(jobId), 4500);
    return () => window.clearTimeout(timer);
  }, [progress]);

  if (!progress || progress.state === "idle") return null;
  if (progress.state === "complete" && progress.job_id === dismissedJobId) {
    return null;
  }

  const isRunning = progress.state === "running";
  const isError = progress.state === "error";
  const stageLabel = STAGE_LABELS[progress.stage] ?? progress.stage;

  return (
    <div className="pointer-events-auto border-t border-zinc-800/90 bg-zinc-900/95 px-5 py-2.5 backdrop-blur">
      <div className="flex items-center justify-between gap-4 text-xs">
        <div className="flex min-w-0 items-center gap-2.5">
          {isRunning && (
            <Loader2 className="h-4 w-4 shrink-0 animate-spin text-indigo-400" />
          )}
          {progress.state === "complete" && (
            <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
          )}
          {isError && (
            <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
          )}
          <span className="font-semibold text-zinc-100">{stageLabel}</span>
          <span className="truncate text-zinc-400">{progress.message}</span>
        </div>

        <div className="flex shrink-0 items-center gap-3 text-[11px] tabular-nums text-zinc-400">
          {progress.total > 0 && isRunning && (
            <span>
              {progress.current} / {progress.total} ({Math.round(progress.percent)}%)
            </span>
          )}
          <span>+{progress.stats.new_photos} new</span>
          <span>{progress.stats.skipped_photos} cached</span>
          {progress.stats.faces_detected > 0 && (
            <span>{progress.stats.faces_detected} faces</span>
          )}
          {!isRunning && (
            <button
              type="button"
              onClick={() => setDismissedJobId(progress.job_id)}
              className="rounded p-0.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200 cursor-pointer"
              aria-label="Dismiss status"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </div>

      {isRunning && (
        <div className="mt-1.5 h-1 w-full overflow-hidden rounded-full bg-zinc-800">
          <div
            className="h-full rounded-full bg-indigo-500 transition-all duration-200"
            style={{ width: `${Math.max(4, Math.min(100, progress.percent))}%` }}
          />
        </div>
      )}
    </div>
  );
}
