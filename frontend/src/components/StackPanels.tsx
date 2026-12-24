import { ArrowLeft, RotateCcw, Scissors, Sparkles, X } from "lucide-react";
import type {
  PhotoSummary,
  StackCoversCompareResponse,
  StackReviewSuggestion,
} from "../api/types";

interface StackReviewPanelProps {
  baseUrl: string;
  suggestions: StackReviewSuggestion[];
  saving: boolean;
  onClose: () => void;
  onResolve: (sugId: number, action: "accept" | "dismiss" | "reject") => void;
}

export function StackReviewPanel({
  baseUrl,
  suggestions,
  saving,
  onClose,
  onResolve,
}: StackReviewPanelProps) {
  return (
    <div className="mx-6 my-2 max-h-[32vh] shrink-0 overflow-y-auto rounded-xl border border-amber-500/30 bg-zinc-900/90 p-3 text-xs">
      <div className="mb-2 flex items-center justify-between">
        <span className="font-medium text-amber-200">
          Uncertain stack suggestions (kept ungrouped until confirmed)
        </span>
        <button type="button" onClick={onClose} className="text-zinc-400 hover:text-white cursor-pointer">
          <X size={14} />
        </button>
      </div>
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        {suggestions.map((sug) => (
          <div key={sug.id} className="flex items-center justify-between gap-2 rounded-lg border border-zinc-800 bg-zinc-950/70 p-2">
            <div className="flex items-center gap-2 min-w-0">
              <img src={`${baseUrl}${sug.left_thumbnail_url}`} alt={sug.left_file_name} className="h-10 w-10 rounded object-cover" />
              <img src={`${baseUrl}${sug.right_thumbnail_url}`} alt={sug.right_file_name} className="h-10 w-10 rounded object-cover" />
              <div className="min-w-0">
                <div className="truncate font-medium text-zinc-200">{sug.left_file_name} &amp; {sug.right_file_name}</div>
                <div className="truncate text-[11px] text-zinc-400">{sug.reason}</div>
              </div>
            </div>
            <div className="flex shrink-0 items-center gap-1">
              <button
                type="button"
                disabled={saving}
                onClick={() => onResolve(sug.id, "accept")}
                className="rounded bg-indigo-600 px-2 py-1 text-[11px] text-white hover:bg-indigo-500 cursor-pointer"
              >
                Combine
              </button>
              <button
                type="button"
                disabled={saving}
                onClick={() => onResolve(sug.id, "reject")}
                className="rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-300 hover:bg-zinc-800 cursor-pointer"
              >
                Separate
              </button>
              <button
                type="button"
                disabled={saving}
                onClick={() => onResolve(sug.id, "dismiss")}
                className="rounded px-1.5 py-1 text-[11px] text-zinc-500 hover:text-zinc-200 cursor-pointer"
              >
                Later
              </button>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

interface StackHeaderBarProps {
  stack: PhotoSummary;
  total: number;
  coverData: StackCoversCompareResponse | null;
  compareCoversOpen: boolean;
  canUndoStack: boolean;
  saving: boolean;
  onBack: () => void;
  onToggleCompareCovers: () => void;
  onResetCover: () => void;
  onUndoStack: () => void;
  onSplitStack: () => void;
  onToggleExpanded: () => void;
}

export function StackHeaderBar({
  stack,
  total,
  coverData,
  compareCoversOpen,
  canUndoStack,
  saving,
  onBack,
  onToggleCompareCovers,
  onResetCover,
  onUndoStack,
  onSplitStack,
  onToggleExpanded,
}: StackHeaderBarProps) {
  return (
    <div className="flex flex-wrap items-center gap-3 border-b border-zinc-800 px-6 py-3 text-sm">
      <button onClick={onBack} className="flex items-center gap-2 text-indigo-300 hover:text-white cursor-pointer">
        <ArrowLeft size={16} /> Photos
      </button>
      <strong>
        {stack.stack_kind === "exact"
          ? "Exact copies"
          : stack.stack_kind === "near_duplicate"
          ? "Edited copies"
          : "Similar shots"}
      </strong>
      <span className="text-zinc-400">{total} photos</span>
      {stack.stack_reason && (
        <span className="rounded-md bg-zinc-900 px-2 py-0.5 text-xs text-zinc-400 ring-1 ring-zinc-800">
          {stack.stack_reason}
        </span>
      )}
      <div className="ml-auto flex flex-wrap items-center gap-2">
        {coverData && coverData.items.length > 0 && (
          <button
            type="button"
            onClick={onToggleCompareCovers}
            className="inline-flex items-center gap-1 rounded-lg border border-indigo-500/40 bg-indigo-950/30 px-2.5 py-1.5 text-xs text-indigo-200 hover:bg-indigo-900/40 cursor-pointer"
          >
            <Sparkles size={13} /> {compareCoversOpen ? "Hide comparison" : "Compare covers"}
          </button>
        )}
        {coverData?.has_manual_override && (
          <button
            type="button"
            disabled={saving}
            onClick={onResetCover}
            className="inline-flex items-center gap-1 rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-xs text-zinc-200 hover:bg-zinc-800 cursor-pointer"
          >
            <RotateCcw size={13} /> Reset cover
          </button>
        )}
        {canUndoStack && (
          <button
            type="button"
            disabled={saving}
            onClick={onUndoStack}
            className="inline-flex items-center gap-1 rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-xs text-zinc-200 hover:bg-zinc-800 cursor-pointer"
          >
            <RotateCcw size={13} /> Undo
          </button>
        )}
        <button
          type="button"
          disabled={saving}
          onClick={onSplitStack}
          className="inline-flex items-center gap-1 rounded-lg border border-rose-500/30 bg-rose-950/30 px-2.5 py-1.5 text-xs text-rose-200 hover:bg-rose-900/40 cursor-pointer"
        >
          <Scissors size={13} /> Split stack
        </button>
        <button
          className="rounded-lg bg-zinc-800 px-3 py-1.5 text-xs hover:bg-zinc-700 cursor-pointer"
          disabled={saving}
          onClick={onToggleExpanded}
        >
          {stack.expanded ? "Regroup" : "Ungroup"}
        </button>
      </div>
    </div>
  );
}

interface StackCoverComparePanelProps {
  baseUrl: string;
  coverData: StackCoversCompareResponse;
  saving: boolean;
  onPinCover: (photoId: number) => void;
}

export function StackCoverComparePanel({
  baseUrl,
  coverData,
  saving,
  onPinCover,
}: StackCoverComparePanelProps) {
  return (
    <div className="mx-6 my-2 max-h-[32vh] shrink-0 overflow-y-auto rounded-xl border border-indigo-500/30 bg-zinc-900/90 p-3 text-xs">
      <div className="mb-2 flex items-center justify-between text-zinc-300">
        <span className="font-medium">
          Cover quality comparison ({coverData.scorer_version})
        </span>
        <span className="text-[11px] text-zinc-500">
          {coverData.has_manual_override
            ? "Manual pin active (always takes precedence)"
            : "Automatic best-shot recommendation active"}
        </span>
      </div>
      <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
        {coverData.items.map((cand) => (
          <div
            key={cand.photo_id}
            className={`flex items-center gap-2.5 rounded-lg border p-2 ${
              cand.is_pinned_cover
                ? "border-emerald-500/50 bg-emerald-950/20"
                : cand.is_recommended_cover
                ? "border-indigo-500/40 bg-indigo-950/20"
                : "border-zinc-800 bg-zinc-950/60"
            }`}
          >
            <img
              src={`${baseUrl}${cand.thumbnail_url}`}
              alt={cand.file_name}
              className="h-12 w-12 shrink-0 rounded object-cover"
            />
            <div className="min-w-0 flex-1">
              <div className="flex items-center gap-1.5">
                <span className="truncate font-medium text-zinc-200">{cand.file_name}</span>
                {cand.is_pinned_cover && (
                  <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] text-emerald-300">
                    Pinned
                  </span>
                )}
                {cand.is_recommended_cover && (
                  <span className="rounded bg-indigo-500/20 px-1.5 py-0.5 text-[10px] text-indigo-300">
                    Best
                  </span>
                )}
              </div>
              <div className="text-[11px] text-zinc-400">
                Score {cand.total_score.toFixed(2)} · Sharp {cand.sharpness.toFixed(1)} · Noise {cand.noise_penalty.toFixed(2)}
              </div>
              <div className="truncate text-[10px] text-zinc-500">
                {cand.reasons.join(" · ")}
              </div>
            </div>
            {!cand.is_pinned_cover && (
              <button
                type="button"
                disabled={saving}
                onClick={() => onPinCover(cand.photo_id)}
                className="shrink-0 rounded bg-zinc-800 px-2 py-1 text-[11px] text-zinc-200 hover:bg-indigo-600 cursor-pointer"
              >
                Pin
              </button>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}
