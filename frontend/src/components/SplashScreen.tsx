import { useEffect, useState } from "react";
import { Cpu, Loader2, RefreshCw, Sparkles } from "lucide-react";
import { isTauriRuntime } from "../api/client";
import type { BackendStartupPhase } from "../hooks/backendStatusPoller";
import { RETRY_BACKEND_EVENT } from "../hooks/useBackendStatus";

interface SplashScreenProps {
  attempts: number;
  baseUrl: string | null;
  phase?: BackendStartupPhase;
  error?: string | null;
  timedOut?: boolean;
  onRetry?: () => void;
}

export function SplashScreen({
  attempts,
  baseUrl,
  phase,
  error,
  timedOut = false,
  onRetry,
}: SplashScreenProps) {
  const [elapsedSec, setElapsedSec] = useState(0);

  useEffect(() => {
    const id = window.setInterval(() => {
      setElapsedSec((s) => s + 1);
    }, 1000);
    return () => window.clearInterval(id);
  }, []);

  const isBrowserOnly = !isTauriRuntime() && !import.meta.env.VITE_API_URL;
  const effectivePhase: BackendStartupPhase =
    phase ??
    (attempts >= 12 || elapsedSec >= 15
      ? "stalled"
      : attempts >= 5 || elapsedSec >= 6
        ? "slow"
        : baseUrl
          ? "connecting"
          : "resolving");

  const isSlowOrStalled =
    attempts > 5 ||
    elapsedSec >= 6 ||
    effectivePhase === "slow" ||
    effectivePhase === "stalled" ||
    timedOut;

  const statusText =
    effectivePhase === "initializing_db"
      ? "Preparing local photo database..."
      : effectivePhase === "stalled"
        ? "Waiting for local Python AI engine..."
        : effectivePhase === "slow"
          ? "Still starting local Python AI engine..."
          : "Starting local Python AI engine...";

  const handleRetry = () => {
    onRetry?.();
    if (typeof window !== "undefined") {
      window.dispatchEvent(new CustomEvent(RETRY_BACKEND_EVENT));
    }
  };

  return (
    <div className="flex h-full w-full flex-col items-center justify-center bg-zinc-950 px-6 text-zinc-100">
      <div className="flex max-w-md flex-col items-center rounded-2xl border border-zinc-800/80 bg-zinc-900/70 p-10 text-center shadow-2xl backdrop-blur">
        <div className="mb-5 flex h-16 w-16 items-center justify-center rounded-2xl bg-indigo-500/15 text-indigo-400 ring-1 ring-indigo-500/30">
          <Sparkles className="h-8 w-8" />
        </div>
        <h1 className="text-xl font-semibold tracking-tight text-white">
          Lumina Photo Gallery
        </h1>
        <p className="mt-2 text-sm text-zinc-400">
          Local photo stacks, people, trips and scenes.
        </p>

        <div className="mt-8 flex items-center gap-2.5 rounded-full border border-zinc-800 bg-zinc-950/80 px-4 py-2 text-xs text-zinc-300">
          <Loader2 className="h-4 w-4 animate-spin text-indigo-400" />
          <span>{statusText}</span>
        </div>

        {effectivePhase === "initializing_db" && (
          <p className="mt-4 text-xs leading-relaxed text-zinc-300">
            Local server connected and finalizing the SQLite photo library. This usually finishes in a few seconds.
          </p>
        )}

        {isSlowOrStalled && isBrowserOnly && (
          <div className="mt-4 space-y-2 text-center">
            <p className="text-sm text-indigo-200">
              Open the Lumina desktop app to start the local engine. This browser page only loads the interface.
            </p>
            <p className="text-xs text-zinc-400">
              For local browser development, start the backend server on port 8765 (or set VITE_API_URL) and retry.
            </p>
          </div>
        )}

        {isSlowOrStalled && !isBrowserOnly && effectivePhase !== "initializing_db" && (
          <div className="mt-4 space-y-2 text-center">
            <p className="text-xs leading-relaxed text-zinc-300">
              {effectivePhase === "stalled" || timedOut
                ? "Startup is taking longer than expected. Check that localhost connections are not blocked by security software, or retry now."
                : "Cold startup can take up to 30 seconds while loading AI models and GPU runtimes. Automatic recovery is active."}
            </p>
            {(error || timedOut) && (
              <p className="text-[11px] text-amber-300/90">
                {error || "Health check timed out — retrying automatically."}
              </p>
            )}
          </div>
        )}

        {(isSlowOrStalled || Boolean(error)) && (
          <button
            type="button"
            onClick={handleRetry}
            className="mt-4 inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-200 hover:bg-zinc-800 hover:text-white cursor-pointer"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Retry now
          </button>
        )}

        <div className="mt-4 flex items-center gap-2 text-[11px] text-zinc-500">
          <Cpu className="h-3.5 w-3.5" />
          <span>
            {baseUrl ? `Waiting on ${baseUrl}/health` : "Allocating local server"}
            {attempts > 2 ? ` (attempt ${attempts})` : ""}
          </span>
        </div>
      </div>
    </div>
  );
}
