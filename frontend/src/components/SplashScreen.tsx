import { Cpu, Loader2, Sparkles } from "lucide-react";
import { isTauriRuntime } from "../api/client";

interface SplashScreenProps {
  attempts: number;
  baseUrl: string | null;
}

export function SplashScreen({ attempts, baseUrl }: SplashScreenProps) {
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
          <span>Starting local Python AI engine...</span>
        </div>
        {attempts > 5 && !isTauriRuntime() && !import.meta.env.VITE_API_URL &&
          <p className="mt-4 text-sm text-indigo-200">
            Open the Lumina desktop app to start the local engine. This browser page only loads the interface.
          </p>}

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
