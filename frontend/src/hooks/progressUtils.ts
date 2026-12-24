import type { ProgressEventPayload, ProgressStats } from "../api/types";

const VALID_STATES = new Set<ProgressEventPayload["state"]>([
  "idle",
  "running",
  "complete",
  "error",
]);

export const STAGE_LABELS: Record<string, string> = {
  scanning: "Scanning folders",
  grouping: "Grouping similar photos",
  ingesting: "Indexing & Thumbnails",
  faces: "Detecting & Grouping Faces",
  locations: "Clustering Trips",
  scenes: "Analyzing Scenes",
  complete: "Indexing Complete",
  error: "Indexing Error",
};

function safeCount(value: unknown): number {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) return 0;
  return Math.floor(value);
}

export function normalizeStats(stats: unknown): ProgressStats {
  const raw = (stats && typeof stats === "object" ? stats : {}) as Record<string, unknown>;
  return {
    new_photos: safeCount(raw.new_photos),
    skipped_photos: safeCount(raw.skipped_photos),
    removed_photos: safeCount(raw.removed_photos),
    errors: safeCount(raw.errors),
    faces_detected: safeCount(raw.faces_detected),
  };
}

export function parseProgressEvent(rawData: string): ProgressEventPayload | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawData);
  } catch {
    return null;
  }
  if (!parsed || typeof parsed !== "object") return null;

  const obj = parsed as Record<string, unknown>;
  if (typeof obj.state !== "string" || !VALID_STATES.has(obj.state as ProgressEventPayload["state"])) {
    return null;
  }

  const state = obj.state as ProgressEventPayload["state"];
  const jobId = typeof obj.job_id === "string" && obj.job_id.trim() ? obj.job_id : null;
  const stage = typeof obj.stage === "string" && obj.stage.trim() ? obj.stage : state;
  const message = typeof obj.message === "string" ? obj.message : "";
  const current = safeCount(obj.current);
  const total = safeCount(obj.total);

  let percent: number;
  if (typeof obj.percent === "number") {
    percent = Number.isFinite(obj.percent) ? Math.max(0, Math.min(100, obj.percent)) : Number.NaN;
  } else if (total > 0) {
    percent = Math.max(0, Math.min(100, (current / total) * 100));
  } else {
    percent = 0;
  }

  return {
    job_id: jobId,
    state,
    stage,
    message,
    current,
    total,
    percent,
    stats: normalizeStats(obj.stats),
    timestamp: typeof obj.timestamp === "string" ? obj.timestamp : "",
  };
}

export interface ProgressDisplayState {
  visible: boolean;
  isRunning: boolean;
  isComplete: boolean;
  isError: boolean;
  isIndeterminate: boolean;
  percent: number | null;
  barWidthPercent: number;
  current: number;
  total: number;
  stageLabel: string;
  message: string;
  stats: ProgressStats;
  dismissKey: string;
}

export function deriveProgressDisplay(
  progress: ProgressEventPayload | null
): ProgressDisplayState | null {
  if (!progress || progress.state === "idle") return null;

  const isRunning = progress.state === "running";
  const isComplete = progress.state === "complete";
  const isError = progress.state === "error";

  const current = safeCount(progress.current);
  const total = safeCount(progress.total);
  const hasFinitePercent =
    typeof progress.percent === "number" && Number.isFinite(progress.percent);
  const isIndeterminate = isRunning && (total <= 0 || !hasFinitePercent);

  const clampedPercent =
    !isIndeterminate && hasFinitePercent
      ? Math.max(0, Math.min(100, progress.percent))
      : null;

  const rawStage = typeof progress.stage === "string" && progress.stage.trim()
    ? progress.stage
    : progress.state;
  const stageLabel =
    STAGE_LABELS[rawStage] ?? (isError ? "Indexing Error" : rawStage);

  const trimmedMessage =
    typeof progress.message === "string" ? progress.message.trim() : "";
  const message =
    trimmedMessage ||
    (isError ? "Indexing failed. Check folder access and try again." : "");

  const stats = normalizeStats(progress.stats);
  const dismissKey = progress.job_id
    ? `${progress.state}:${progress.job_id}`
    : `${progress.state}:anon:${progress.timestamp || message}`;

  return {
    visible: true,
    isRunning,
    isComplete,
    isError,
    isIndeterminate,
    percent: clampedPercent,
    barWidthPercent:
      clampedPercent === null ? 100 : Math.max(4, Math.min(100, clampedPercent)),
    current,
    total,
    stageLabel,
    message,
    stats,
    dismissKey,
  };
}

export interface RefreshSlices {
  stats?: boolean;
  folders?: boolean;
  people?: boolean;
  trips?: boolean;
  categories?: boolean;
  grid?: boolean;
}

export function isAbortError(err: unknown): boolean {
  if (!err || typeof err !== "object") return false;
  return (err as { name?: unknown }).name === "AbortError";
}

export function resolveStageRefreshTargets(
  stage: string | undefined,
  prevStage?: string | undefined
): RefreshSlices | null {
  if (!stage || stage === prevStage) return null;
  switch (stage) {
    case "grouping":
      return { stats: true, folders: true, grid: true };
    case "faces":
      return { stats: true, grid: true };
    case "locations":
      return { stats: true, people: true };
    case "scenes":
      return { stats: true, trips: true };
    case "error":
      return { stats: true, folders: true };
    default:
      return null;
  }
}
