import { useEffect, useState } from "react";
import { AlertCircle, CheckCircle2, Loader2, X } from "lucide-react";
import type { ProgressEventPayload } from "../api/types";
import { deriveProgressDisplay } from "../hooks/progressUtils";

interface ProgressBarProps {
  progress: ProgressEventPayload | null;
}

export function ProgressBar({ progress }: ProgressBarProps) {
  const [dismissedKey, setDismissedKey] = useState<string | null>(null);
  const display = deriveProgressDisplay(progress);

  useEffect(() => {
    if (!display) return;
    if (display.isRunning) {
      setDismissedKey(null);
      return;
    }
    if (!display.isComplete) return;
    const key = display.dismissKey;
    const timer = window.setTimeout(() => setDismissedKey(key), 4500);
    return () => window.clearTimeout(timer);
  }, [display?.isRunning, display?.isComplete, display?.dismissKey]);

  if (!display) return null;
  if (!display.isRunning && display.dismissKey === dismissedKey) {
    return null;
  }

  return (
    <div
      role={display.isError ? "alert" : "status"}
      aria-live={display.isError ? "assertive" : "polite"}
      className={
        display.isError
          ? "pointer-events-auto border-t border-rose-500/40 bg-zinc-900/95 px-5 py-2.5 backdrop-blur"
          : "pointer-events-auto border-t border-zinc-800/90 bg-zinc-900/95 px-5 py-2.5 backdrop-blur"
      }
    >
      <div className="flex items-center justify-between gap-4 text-xs">
        <div className="flex min-w-0 items-center gap-2.5">
          {display.isRunning && (
            <Loader2 className="h-4 w-4 shrink-0 animate-spin text-indigo-400" />
          )}
          {display.isComplete && (
            <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
          )}
          {display.isError && (
            <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
          )}
          <span
            className={
              display.isError
                ? "shrink-0 font-semibold text-rose-200"
                : "shrink-0 font-semibold text-zinc-100"
            }
          >
            {display.stageLabel}
          </span>
          {display.message && (
            <span
              title={display.message}
              className={
                display.isError
                  ? "truncate text-rose-200/80"
                  : "truncate text-zinc-400"
              }
            >
              {display.message}
            </span>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-3 text-[11px] tabular-nums text-zinc-400">
          {display.isRunning &&
            (!display.isIndeterminate && display.percent !== null ? (
              <span>
                {display.current} / {display.total} ({Math.round(display.percent)}%)
              </span>
            ) : (
              <span className="text-indigo-300/90">Working…</span>
            ))}
          <span>+{display.stats.new_photos} new</span>
          <span>{display.stats.skipped_photos} cached</span>
          {display.stats.faces_detected > 0 && (
            <span>{display.stats.faces_detected} faces</span>
          )}
          {display.stats.errors > 0 && (
            <span className="text-rose-300">
              {display.stats.errors}{" "}
              {display.stats.errors === 1 ? "error" : "errors"}
            </span>
          )}
          {!display.isRunning && (
            <button
              type="button"
              onClick={() => setDismissedKey(display.dismissKey)}
              className="rounded p-0.5 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200 cursor-pointer"
              aria-label="Dismiss status"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </div>

      {display.isRunning && (
        <div
          role="progressbar"
          aria-label={display.stageLabel}
          aria-valuemin={display.isIndeterminate ? undefined : 0}
          aria-valuemax={display.isIndeterminate ? undefined : 100}
          aria-valuenow={
            display.isIndeterminate || display.percent === null
              ? undefined
              : Math.round(display.percent)
          }
          aria-valuetext={display.isIndeterminate ? "In progress" : undefined}
          className="mt-1.5 h-1 w-full overflow-hidden rounded-full bg-zinc-800"
        >
          <div
            className={
              display.isIndeterminate
                ? "h-full w-full animate-pulse rounded-full bg-indigo-500/75"
                : "h-full rounded-full bg-indigo-500 transition-all duration-200"
            }
            style={
              display.isIndeterminate
                ? undefined
                : { width: `${display.barWidthPercent}%` }
            }
          />
        </div>
      )}
    </div>
  );
}
