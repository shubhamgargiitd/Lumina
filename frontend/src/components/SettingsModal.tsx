import { useEffect, useState } from "react";
import { Cpu, Database, Loader2, RefreshCw, Save, Trash2, X } from "lucide-react";
import {
  type BackupStatus,
  createBackup,
  fetchBackups,
  fetchCacheStats,
  fetchHealth,
  fetchSettings,
  rebuildCaches,
  triggerRecluster,
  updateSettings,
} from "../api/client";
import type { CacheStatsResponse, HealthResponse, SettingsPayload } from "../api/types";

import { FaceModelPicker } from "./FaceModelPicker";

interface SettingsModalProps {
  baseUrl: string;
  health: HealthResponse | null;
  onHealthChange: (health: HealthResponse) => void;
  onClose: () => void;
  onJobStarted: () => void;
}

export function SettingsModal({
  baseUrl,
  health,
  onHealthChange,
  onClose,
  onJobStarted,
}: SettingsModalProps) {
  const [settings, setSettings] = useState<SettingsPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [reclustering, setReclustering] = useState(false);
  const [cacheStats, setCacheStats] = useState<CacheStatsResponse | null>(null);
  const [rebuildingCache, setRebuildingCache] = useState(false);
  const [backups, setBackups] = useState<BackupStatus | null>(null);
  const [backingUp, setBackingUp] = useState(false);
  const [backupNotice, setBackupNotice] = useState("");

  async function saveBackup() {
    setBackingUp(true);
    setBackupNotice("");
    try {
      setBackups(await createBackup(baseUrl));
      setBackupNotice("Catalog backup verified.");
    } catch (err) {
      setBackupNotice(err instanceof Error ? err.message : "Could not back up the catalog.");
    } finally {
      setBackingUp(false);
    }
  }
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    void fetchBackups(baseUrl).then(result => {
      if (!cancelled) setBackups(result);
    }).catch(() => {
      if (!cancelled) setBackupNotice("Backup status unavailable.");
    });
    void Promise.all([fetchSettings(baseUrl), fetchCacheStats(baseUrl).catch(() => null)])
      .then(([res, statsRes]) => {
        if (!cancelled) {
          setSettings(res);
          if (statsRes) setCacheStats(statsRes);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to load settings");
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [baseUrl]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onClose]);

  const handleSave = async () => {
    if (!settings) return;
    setSaving(true);
    setError(null);
    setMessage(null);
    try {
      const updated = await updateSettings(baseUrl, settings);
      setSettings(updated);
      setMessage("Settings saved.");
      onHealthChange(await fetchHealth(baseUrl));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save settings");
    } finally {
      setSaving(false);
    }
  };

  const handleRecluster = async () => {
    setReclustering(true);
    setError(null);
    setMessage(null);
    try {
      const res = await triggerRecluster(baseUrl);
      setMessage(`Re-clustering queued (job ${res.job_id.slice(0, 8)}).`);
      onJobStarted();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start re-clustering");
    } finally {
      setReclustering(false);
    }
  };

  const handleRebuildCaches = async () => {
    setRebuildingCache(true);
    setError(null);
    setMessage(null);
    try {
      const res = await rebuildCaches(baseUrl, false);
      setCacheStats(res.stats);
      setMessage("Derived caches cleared (manual edits preserved) and rebuild queued.");
      onJobStarted();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to rebuild caches");
    } finally {
      setRebuildingCache(false);
    }
  };

  const hw = health?.hardware;
  const isCuda = health?.gpu_available ?? false;
  const onnxProvider = hw?.onnx_provider ?? (isCuda ? "CUDAExecutionProvider" : "CPUExecutionProvider");

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="flex max-h-[88vh] w-full max-w-xl flex-col overflow-hidden rounded-2xl border border-zinc-800 bg-zinc-950 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-zinc-800 px-5 py-3.5">
          <div className="flex items-center gap-2">
            <Cpu className="h-4 w-4 text-indigo-400" />
            <h2 className="text-sm font-semibold text-zinc-100">Settings & Hardware</h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100 cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 space-y-5 overflow-y-auto p-5 text-xs">
          {/* Hardware status */}
          <div className="rounded-xl border border-zinc-800/80 bg-zinc-900/50 p-3.5">
            <div className="mb-2 flex items-center justify-between">
              <span className="font-semibold text-zinc-200">Hardware Acceleration</span>
              <span
                className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                  isCuda
                    ? "bg-emerald-500/15 text-emerald-300 ring-1 ring-emerald-500/30"
                    : "bg-amber-500/15 text-amber-300 ring-1 ring-amber-500/30"
                }`}
              >
                {isCuda ? "CUDA Active" : "CPU Mode"}
              </span>
            </div>
            <div className="space-y-1 text-zinc-400">
              <div className="flex justify-between">
                <span>Device</span>
                <span className="text-zinc-200">{hw?.device_name || health?.device_name || "Unknown"}</span>
              </div>
              <div className="flex justify-between">
                <span>ONNX Provider</span>
                <span className="text-zinc-200">{onnxProvider}</span>
              </div>
              {hw?.fallback_reason && (
                <div className="mt-1.5 rounded-lg bg-amber-950/40 px-2.5 py-1.5 text-[11px] text-amber-300">
                  Fallback: {hw.fallback_reason}
                </div>
              )}
            </div>
          </div>

          <section className="space-y-2 rounded-xl border border-zinc-800 bg-zinc-900/50 p-3.5">
            <div className="flex items-center justify-between gap-2">
              <h3 className="font-semibold text-zinc-200">Catalog backups</h3>
              <button type="button" disabled={backingUp} onClick={() => void saveBackup()}
                className="rounded-lg bg-indigo-600 px-3 py-1.5 font-medium text-white hover:bg-indigo-500 disabled:opacity-50">
                {backingUp ? "Verifying…" : "Back up now"}
              </button>
            </div>
            <p className="text-zinc-400">Keeps seven automatic copies of your catalog, including people and stack corrections. Manual backups stay until you remove them. Photos are stored separately.</p>
            {backups && <p className="text-zinc-200" title={backups.latest ?? undefined}>
              {backups.latest_ms ? "Last saved " + new Date(backups.latest_ms).toLocaleString() : "No backups yet"}
            </p>}
            <p className="text-zinc-400">Look in the backups folder next to gallery.db. See DESKTOP.md for recovery instructions.</p>
            <div role="status" className="text-indigo-200">{backupNotice || backups?.warning}</div>
          </section>

          {loading ? (
            <div className="flex items-center justify-center py-8">
              <Loader2 className="h-5 w-5 animate-spin text-indigo-400" />
            </div>
          ) : settings ? (
            <>
              {/* Watcher & GPU toggles */}
              <div className="space-y-2.5 rounded-xl border border-zinc-800/80 bg-zinc-900/50 p-3.5">
                <label className="flex items-center justify-between cursor-pointer">
                  <div>
                    <div className="font-medium text-zinc-200">Auto-Watch Folders</div>
                    <div className="text-[11px] text-zinc-500">
                      Automatically index new or modified photos in registered folders
                    </div>
                  </div>
                  <input
                    type="checkbox"
                    checked={settings.watcher_enabled}
                    onChange={(e) =>
                      setSettings({ ...settings, watcher_enabled: e.target.checked })
                    }
                    className="h-4 w-4 accent-indigo-500"
                  />
                </label>

                <label className="flex items-center justify-between pt-2 border-t border-zinc-800/70 cursor-pointer">
                  <div>
                    <div className="font-medium text-zinc-200">Prefer GPU</div>
                    <div className="text-[11px] text-zinc-500">
                      Use CUDA for face detection and OpenCLIP embeddings when available
                    </div>
                  </div>
                  <input
                    type="checkbox"
                    checked={settings.prefer_gpu}
                    onChange={(e) =>
                      setSettings({ ...settings, prefer_gpu: e.target.checked })
                    }
                    className="h-4 w-4 accent-indigo-500"
                  />
                </label>
              </div>

              <FaceModelPicker settings={settings} saving={saving}
                onChange={model_name => setSettings({ ...settings, faces: { ...settings.faces, model_name } })}/>

              {/* Thresholds */}
              <div className="grid grid-cols-2 gap-3 rounded-xl border border-zinc-800/80 bg-zinc-900/50 p-3.5">
                <div>
                  <label className="block text-[11px] text-zinc-400 mb-1">
                    Face Det Threshold
                  </label>
                  <input
                    type="number"
                    step="0.01"
                    min="0.1"
                    max="0.99"
                    value={settings.faces.det_thresh}
                    onChange={(e) =>
                      setSettings({
                        ...settings,
                        faces: { ...settings.faces, det_thresh: Number(e.target.value) },
                      })
                    }
                    className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-zinc-100"
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-zinc-400 mb-1">
                    Face Cluster Eps
                  </label>
                  <input
                    type="number"
                    step="0.01"
                    min="0.1"
                    max="1.0"
                    value={settings.faces.dbscan_eps}
                    onChange={(e) =>
                      setSettings({
                        ...settings,
                        faces: { ...settings.faces, dbscan_eps: Number(e.target.value) },
                      })
                    }
                    className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-zinc-100"
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-zinc-400 mb-1">
                    Scene Batch Size (GPU)
                  </label>
                  <input
                    type="number"
                    step="1"
                    min="1"
                    max="128"
                    value={settings.scenes.batch_size_gpu}
                    onChange={(e) =>
                      setSettings({
                        ...settings,
                        scenes: { ...settings.scenes, batch_size_gpu: Number(e.target.value) },
                      })
                    }
                    className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-zinc-100"
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-zinc-400 mb-1">
                    Zero-Shot Threshold
                  </label>
                  <input
                    type="number"
                    step="0.01"
                    min="0.05"
                    max="0.9"
                    value={settings.scenes.zero_shot_threshold}
                    onChange={(e) =>
                      setSettings({
                        ...settings,
                        scenes: {
                          ...settings.scenes,
                          zero_shot_threshold: Number(e.target.value),
                        },
                      })
                    }
                    className="w-full rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-zinc-100"
                  />
                </div>
              </div>

              <div className="rounded-xl border border-zinc-800/80 bg-zinc-900/50 p-3.5">
                <div className="mb-1.5 flex items-center justify-between">
                  <span className="inline-flex items-center gap-1.5 font-semibold text-zinc-200">
                    <Database className="h-3.5 w-3.5 text-indigo-400" />
                    Persistent Derived Caches
                  </span>
                  <button
                    type="button"
                    disabled={rebuildingCache}
                    onClick={() => void handleRebuildCaches()}
                    className="inline-flex items-center gap-1 rounded-lg border border-zinc-700 bg-zinc-950 px-2.5 py-1 text-[11px] font-medium text-zinc-200 hover:bg-zinc-800 disabled:opacity-50 cursor-pointer"
                  >
                    <Trash2 className="h-3 w-3" />
                    {rebuildingCache ? "Rebuilding..." : "Rebuild Caches"}
                  </button>
                </div>
                {cacheStats ? (
                  <p className="text-[11px] text-zinc-400">
                    {(cacheStats.disk_bytes / (1024 * 1024)).toFixed(2)} MiB used of{" "}
                    {(cacheStats.max_cache_bytes / (1024 * 1024)).toFixed(0)} MiB ·{" "}
                    {(cacheStats.entries.grouping_features_cache ?? 0) +
                      (cacheStats.entries.media_face_cache ?? 0) +
                      (cacheStats.entries.media_clip_cache ?? 0)}{" "}
                    cached artifacts. Clearing preserves manual merges, covers, and stack edits.
                  </p>
                ) : (
                  <p className="text-[11px] text-zinc-400">
                    Derived caches speed up scans; clearing preserves manual edits.
                  </p>
                )}
              </div>
            </>
          ) : null}

          {error && (
            <div className="rounded-lg bg-rose-950/50 px-3 py-2 text-rose-300 ring-1 ring-rose-500/30">
              {error}
            </div>
          )}
          {message && (
            <div className="rounded-lg bg-emerald-950/50 px-3 py-2 text-emerald-300 ring-1 ring-emerald-500/30">
              {message}
            </div>
          )}
        </div>

        <div className="flex items-center justify-between border-t border-zinc-800 px-5 py-3.5">
          <button
            type="button"
            disabled={reclustering}
            onClick={() => void handleRecluster()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-200 hover:bg-zinc-800 disabled:opacity-50 cursor-pointer"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${reclustering ? "animate-spin" : ""}`} />
            Re-cluster All
          </button>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg px-3 py-1.5 text-xs text-zinc-400 hover:text-zinc-200 cursor-pointer"
            >
              Close
            </button>
            <button
              type="button"
              disabled={saving || !settings}
              onClick={() => void handleSave()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-50 cursor-pointer"
            >
              <Save className="h-3.5 w-3.5" />
              {saving ? "Saving..." : "Save"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
