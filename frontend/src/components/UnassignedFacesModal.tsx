import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Check,
  ChevronLeft,
  ChevronRight,
  Clock,
  Eye,
  Loader2,
  RefreshCw,
  RotateCcw,
  Sparkles,
  User,
  UserPlus,
  UserX,
  X,
} from "lucide-react";
import {
  assignUnassignedFaces,
  deleteFaceRejection,
  dismissUnassignedFace,
  fetchFaceRejections,
  fetchUnassignedFaces,
  previewFaceAssignment,
  rejectUnassignedFace,
  restoreDismissedUnassignedFaces,
} from "../api/client";
import type {
  FaceAssignmentPreviewResponse,
  FaceRejectionItem,
  PersonCluster,
  UnassignedFaceCandidate,
  UnassignedFacesResponse,
} from "../api/types";

interface UnassignedFacesModalProps {
  baseUrl: string;
  people: PersonCluster[];
  initialTargetId: number | null;
  membershipVersion?: number;
  refreshKey?: number;
  onClose: () => void;
  onAssigned: (message: string) => void;
  onChanged: () => void;
}

const BROWSE_PAGE_SIZE = 24;

export function UnassignedFacesModal({
  baseUrl,
  people,
  initialTargetId,
  membershipVersion,
  refreshKey = 0,
  onClose,
  onAssigned,
  onChanged,
}: UnassignedFacesModalProps) {
  const [targetId, setTargetId] = useState<number | null>(
    initialTargetId ?? (people.length > 0 ? people[0].id : null)
  );
  const [mode, setMode] = useState<"ranked" | "all">(
    initialTargetId != null ? "ranked" : "all"
  );
  const [scoringMode, setScoringMode] = useState<"centroid" | "multi_exemplar">("centroid");
  const [offset, setOffset] = useState(0);

  const [data, setData] = useState<UnassignedFacesResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [retryTick, setRetryTick] = useState(0);

  const [selectedFaceIds, setSelectedFaceIds] = useState<number[]>([]);
  const [preview, setPreview] = useState<FaceAssignmentPreviewResponse | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [busyAction, setBusyAction] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);

  const [fullPhotoCandidate, setFullPhotoCandidate] = useState<UnassignedFaceCandidate | null>(null);
  const [fullImgFallback, setFullImgFallback] = useState(false);
  const [brokenCropIds, setBrokenCropIds] = useState<Record<number, boolean>>({});

  const [rejectionsOpen, setRejectionsOpen] = useState(false);
  const [rejections, setRejections] = useState<FaceRejectionItem[]>([]);
  const [rejectionsLoading, setRejectionsLoading] = useState(false);

  const reqSeqRef = useRef(0);
  const previewSeqRef = useRef(0);

  // Keep targetId valid if people list refreshes
  useEffect(() => {
    if (targetId != null && people.some((p) => p.id === targetId)) return;
    if (initialTargetId != null && people.some((p) => p.id === initialTargetId)) {
      setTargetId(initialTargetId);
    } else if (people.length === 0) {
      setTargetId(null);
    }
  }, [people, targetId, initialTargetId]);

  // Reset selections when switching target or mode
  useEffect(() => {
    setSelectedFaceIds([]);
    setPreview(null);
    setActionError(null);
    setOffset(0);
  }, [targetId, mode, scoringMode]);

  // Load unassigned faces (ranked or browse all) with stale-request cancellation
  useEffect(() => {
    const seq = ++reqSeqRef.current;
    const controller = new AbortController();
    setLoading(true);
    setError(null);

    const effectiveMode = targetId == null ? "all" : mode;
    void fetchUnassignedFaces(baseUrl, {
      targetPersonId: targetId,
      mode: effectiveMode,
      scoringMode,
      offset: effectiveMode === "all" ? offset : 0,
      limit: effectiveMode === "ranked" ? 10 : BROWSE_PAGE_SIZE,
      signal: controller.signal,
    })
      .then((res) => {
        if (reqSeqRef.current !== seq) return;
        setData(res);
        // Clear any selected faces no longer present in the result or on conflicting photos
        const validIds = new Set(res.items.map((it) => it.face_id));
        setSelectedFaceIds((prev) => {
          const next = prev.filter((id) => validIds.has(id));
          return next.length === prev.length ? prev : next;
        });
      })
      .catch((err) => {
        if (controller.signal.aborted || reqSeqRef.current !== seq) return;
        setError(err instanceof Error ? err.message : "Could not load unassigned faces");
      })
      .finally(() => {
        if (reqSeqRef.current === seq) {
          setLoading(false);
        }
      });

    return () => {
      controller.abort();
    };
  }, [baseUrl, targetId, mode, scoringMode, offset, retryTick, membershipVersion]);

  const items: UnassignedFaceCandidate[] = data?.items ?? [];

  // Track which photo IDs are already selected so we block picking two faces from the same photo
  const selectedPhotoIds = useMemo(() => {
    const set = new Set<number>();
    for (const item of items) {
      if (selectedFaceIds.includes(item.face_id)) {
        set.add(item.photo_id);
      }
    }
    return set;
  }, [items, selectedFaceIds]);

  // Load authoritative distinct-photo union preview whenever selection changes
  useEffect(() => {
    if (targetId == null || selectedFaceIds.length === 0) {
      setPreview(null);
      setPreviewLoading(false);
      return;
    }
    const seq = ++previewSeqRef.current;
    setPreviewLoading(true);
    setActionError(null);

    void previewFaceAssignment(
      baseUrl,
      targetId,
      selectedFaceIds,
      data?.membership_version ?? membershipVersion
    )
      .then((res) => {
        if (previewSeqRef.current !== seq) return;
        setPreview(res);
      })
      .catch((err) => {
        if (previewSeqRef.current !== seq) return;
        setPreview(null);
        setActionError(err instanceof Error ? err.message : "Could not preview assignment");
      })
      .finally(() => {
        if (previewSeqRef.current === seq) {
          setPreviewLoading(false);
        }
      });
  }, [baseUrl, targetId, selectedFaceIds, data?.membership_version, membershipVersion]);

  // Keyboard Escape handling
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        if (fullPhotoCandidate) {
          setFullPhotoCandidate(null);
        } else if (rejectionsOpen) {
          setRejectionsOpen(false);
        } else {
          onClose();
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [fullPhotoCandidate, rejectionsOpen, onClose]);

  const toggleFaceSelection = useCallback(
    (item: UnassignedFaceCandidate) => {
      setActionError(null);
      setSelectedFaceIds((prev) => {
        if (prev.includes(item.face_id)) {
          return prev.filter((id) => id !== item.face_id);
        }
        if (item.same_photo_as_target || item.was_explicitly_removed || item.is_rejected) {
          return prev;
        }
        if (selectedPhotoIds.has(item.photo_id)) {
          setActionError(
            `Cannot select two faces from the same photo (${item.file_name}) for one person.`
          );
          return prev;
        }
        return [...prev, item.face_id];
      });
    },
    [selectedPhotoIds]
  );

  const handleConfirmAssign = async () => {
    if (targetId == null || selectedFaceIds.length === 0 || !preview) return;
    setBusyAction(true);
    setActionError(null);
    try {
      const res = await assignUnassignedFaces(baseUrl, {
        targetId,
        faceIds: selectedFaceIds,
        expectedVersion: preview.membership_version,
      });
      onAssigned(
        `Assigned ${res.assigned_count} face${res.assigned_count === 1 ? "" : "s"} to ${res.name} (${res.photo_count} photos).`
      );
      setSelectedFaceIds([]);
      setPreview(null);
      onChanged();
      setRetryTick((t) => t + 1);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Failed to assign selected faces");
      onChanged();
      setRetryTick((t) => t + 1);
    } finally {
      setBusyAction(false);
    }
  };

  const handleRejectFace = async (item: UnassignedFaceCandidate) => {
    if (targetId == null) return;
    setBusyAction(true);
    setActionError(null);
    try {
      await rejectUnassignedFace(
        baseUrl,
        targetId,
        item.face_id,
        data?.membership_version ?? membershipVersion
      );
      setSelectedFaceIds((prev) => prev.filter((id) => id !== item.face_id));
      onChanged();
      setRetryTick((t) => t + 1);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Failed to reject face");
    } finally {
      setBusyAction(false);
    }
  };

  const handleDismissFace = async (item: UnassignedFaceCandidate) => {
    if (targetId == null) return;
    setBusyAction(true);
    setActionError(null);
    try {
      await dismissUnassignedFace(
        baseUrl,
        targetId,
        item.face_id,
        data?.membership_version ?? membershipVersion
      );
      setSelectedFaceIds((prev) => prev.filter((id) => id !== item.face_id));
      setRetryTick((t) => t + 1);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Failed to dismiss face");
    } finally {
      setBusyAction(false);
    }
  };

  const handleRestoreDismissed = async () => {
    if (targetId == null) return;
    setBusyAction(true);
    setActionError(null);
    try {
      await restoreDismissedUnassignedFaces(baseUrl, targetId);
      setRetryTick((t) => t + 1);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Could not restore dismissed faces");
    } finally {
      setBusyAction(false);
    }
  };

  const openRejectionsDrawer = async () => {
    if (targetId == null) return;
    setRejectionsOpen(true);
    setRejectionsLoading(true);
    setActionError(null);
    try {
      const res = await fetchFaceRejections(baseUrl, targetId);
      setRejections(res.items);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Could not load rejected faces");
    } finally {
      setRejectionsLoading(false);
    }
  };

  const handleRestoreRejected = async (rejectionId: number) => {
    if (targetId == null) return;
    setBusyAction(true);
    setActionError(null);
    try {
      await deleteFaceRejection(baseUrl, targetId, rejectionId);
      setRejections((prev) => prev.filter((r) => r.id !== rejectionId));
      onChanged();
      setRetryTick((t) => t + 1);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Could not restore rejected face");
    } finally {
      setBusyAction(false);
    }
  };

  const targetObj = data?.target ?? null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Recover missing photos from unassigned faces"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="flex max-h-[90vh] w-full max-w-5xl flex-col overflow-hidden rounded-2xl border border-zinc-800 bg-zinc-950 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800 px-5 py-3.5">
          <div className="flex items-center gap-2.5 min-w-0">
            <UserPlus className="h-4 w-4 shrink-0 text-indigo-400" />
            <div className="min-w-0">
              <h3 className="truncate text-sm font-semibold text-zinc-100">
                {targetObj ? `Find Missing Photos · ${targetObj.name}` : "Unassigned Faces"}
              </h3>
              <p className="text-[11px] text-zinc-500">
                Review unassigned detections and confirm individually · Nothing is assigned automatically
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* Target picker */}
            <label className="flex items-center gap-1.5 text-xs text-zinc-400">
              <span>Target:</span>
              <select
                aria-label="Target person"
                value={targetId ?? ""}
                onChange={(e) => {
                  const val = e.target.value ? Number(e.target.value) : null;
                  setTargetId(val);
                  if (val == null) setMode("all");
                }}
                className="rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-xs text-zinc-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400"
              >
                <option value="">None (browse only)</option>
                {people.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name} ({p.photo_count} photos)
                  </option>
                ))}
              </select>
            </label>

            <button
              type="button"
              aria-label="Close unassigned faces"
              onClick={onClose}
              className="rounded-lg p-1.5 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400 cursor-pointer"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Target representative strip + controls */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800/80 bg-zinc-900/40 px-5 py-2.5">
          {targetObj ? (
            <div className="flex items-center gap-3 min-w-0">
              <div className="flex items-center gap-1.5">
                {targetObj.sample_faces.slice(0, 5).map((sf) => (
                  <img
                    key={sf.id}
                    src={`${baseUrl}${sf.face_url}?v=${refreshKey}`}
                    alt={`${targetObj.name} face ${sf.id}`}
                    className="h-9 w-9 rounded-lg object-cover ring-1 ring-zinc-700"
                  />
                ))}
              </div>
              <div className="text-[11px] text-zinc-400">
                <span className="font-medium text-zinc-200">{targetObj.name}</span> ·{" "}
                {targetObj.photo_count} {targetObj.photo_count === 1 ? "photo" : "photos"}
              </div>
            </div>
          ) : (
            <div className="text-xs text-zinc-400">
              Select a target person above to enable ranked matching and assignment.
            </div>
          )}

          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex rounded-lg border border-zinc-800 bg-zinc-900 p-0.5 text-[11px]">
              <button
                type="button"
                disabled={targetId == null}
                onClick={() => setMode("ranked")}
                className={`rounded-md px-2.5 py-1 font-medium transition cursor-pointer disabled:opacity-40 ${
                  mode === "ranked" && targetId != null
                    ? "bg-indigo-600 text-white"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                Suggested (Top 10)
              </button>
              <button
                type="button"
                onClick={() => setMode("all")}
                className={`rounded-md px-2.5 py-1 font-medium transition cursor-pointer ${
                  mode === "all" || targetId == null
                    ? "bg-indigo-600 text-white"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                Browse All{data ? ` (${data.total_unassigned})` : ""}
              </button>
            </div>

            {mode === "ranked" && targetId != null && data?.ranking_available && (
              <select
                aria-label="Ranking method"
                value={scoringMode}
                onChange={(e) =>
                  setScoringMode(e.target.value === "multi_exemplar" ? "multi_exemplar" : "centroid")
                }
                className="rounded-lg border border-zinc-800 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-300 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400"
              >
                <option value="centroid">Centroid baseline</option>
                <option value="multi_exemplar">Multi-exemplar (Experimental)</option>
              </select>
            )}

            {targetId != null && (data?.dismissed_count ?? 0) > 0 && (
              <button
                type="button"
                disabled={busyAction}
                onClick={() => void handleRestoreDismissed()}
                className="inline-flex items-center gap-1 rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-[11px] text-zinc-300 hover:bg-zinc-800 cursor-pointer"
              >
                <RotateCcw className="h-3 w-3" />
                Restore {data?.dismissed_count} Later
              </button>
            )}

            {targetId != null && (data?.rejected_count ?? 0) > 0 && (
              <button
                type="button"
                onClick={() => void openRejectionsDrawer()}
                className="inline-flex items-center gap-1 rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-[11px] text-zinc-300 hover:bg-zinc-800 cursor-pointer"
              >
                <UserX className="h-3 w-3" />
                Rejected ({data?.rejected_count})
              </button>
            )}
          </div>
        </div>

        {/* Body */}
        <div className="min-h-0 flex-1 overflow-y-auto p-5">
          {actionError && (
            <div
              role="alert"
              className="mb-4 flex items-center justify-between gap-2 rounded-lg bg-rose-950/50 px-3 py-2 text-xs text-rose-300 ring-1 ring-rose-500/30"
            >
              <span>{actionError}</span>
              <button
                type="button"
                onClick={() => setActionError(null)}
                className="rounded p-0.5 hover:bg-rose-900/50 cursor-pointer"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          )}

          {data && !data.ranking_available && targetId != null && (
            <div className="mb-4 flex items-center gap-2 rounded-lg border border-amber-500/30 bg-amber-950/30 px-3 py-2 text-xs text-amber-200">
              <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
              <span>
                {data.ranking_unavailable_reason ||
                  "Ranking is unavailable for this profile; manual browsing remains active."}
              </span>
            </div>
          )}

          {loading ? (
            <div className="flex flex-col items-center justify-center gap-3 py-16 text-xs text-zinc-400">
              <Loader2 className="h-6 w-6 animate-spin text-indigo-400" />
              <span>Loading unassigned faces...</span>
            </div>
          ) : error ? (
            <div role="alert" className="rounded-xl border border-rose-500/30 bg-rose-950/30 p-5 text-center">
              <p className="text-sm font-medium text-rose-200">Could not load unassigned faces</p>
              <p className="mt-1 text-xs text-rose-300/90">{error}</p>
              <button
                type="button"
                onClick={() => setRetryTick((t) => t + 1)}
                className="mt-3 inline-flex items-center gap-1.5 rounded-lg bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-100 hover:bg-zinc-700 cursor-pointer"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                Retry
              </button>
            </div>
          ) : items.length === 0 ? (
            <div className="flex flex-col items-center justify-center py-12 text-center">
              <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl bg-zinc-900 text-zinc-500 ring-1 ring-zinc-800">
                <User className="h-6 w-6" />
              </div>
              <p className="text-sm font-medium text-zinc-200">
                {mode === "ranked" && targetObj
                  ? `No ranked unassigned matches for ${targetObj.name}`
                  : "No unassigned faces to review"}
              </p>
              <p className="mt-1 max-w-md text-xs text-zinc-500">
                {mode === "ranked" && (data?.total_unassigned ?? 0) > 0
                  ? `${data?.total_unassigned} unassigned faces exist in the library, including low-confidence or ambiguous detections.`
                  : "All eligible unassigned faces have already been assigned, rejected, or dismissed."}
              </p>
              {mode === "ranked" && (data?.total_unassigned ?? 0) > 0 && (
                <button
                  type="button"
                  onClick={() => setMode("all")}
                  className="mt-4 inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-200 hover:bg-zinc-800 cursor-pointer"
                >
                  Browse All ({data?.total_unassigned})
                </button>
              )}
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
              {items.map((item) => {
                const isSelected = selectedFaceIds.includes(item.face_id);
                const samePhotoSelectedElsewhere =
                  !isSelected && selectedPhotoIds.has(item.photo_id);
                const blocked =
                  targetId == null ||
                  item.same_photo_as_target ||
                  item.was_explicitly_removed ||
                  item.is_rejected ||
                  samePhotoSelectedElsewhere;

                return (
                  <div
                    key={item.face_id}
                    className={`flex flex-col justify-between rounded-xl border p-3 transition ${
                      isSelected
                        ? "border-indigo-500 bg-indigo-950/25 ring-1 ring-indigo-500/40"
                        : "border-zinc-800 bg-zinc-900/60 hover:border-zinc-700"
                    }`}
                  >
                    <div className="flex gap-3">
                      <div className="relative h-20 w-20 shrink-0 overflow-hidden rounded-lg bg-zinc-900 ring-1 ring-zinc-800">
                        {!brokenCropIds[item.face_id] ? (
                          <img
                            src={`${baseUrl}${item.face_url}`}
                            alt={`Unassigned face ${item.face_id} in ${item.file_name}`}
                            loading="lazy"
                            onError={() =>
                              setBrokenCropIds((prev) => ({ ...prev, [item.face_id]: true }))
                            }
                            className="h-full w-full object-cover"
                          />
                        ) : (
                          <div className="flex h-full w-full flex-col items-center justify-center gap-1 text-[10px] text-zinc-500">
                            <AlertTriangle className="h-4 w-4 text-amber-400" />
                            <span>Missing</span>
                          </div>
                        )}
                      </div>

                      <div className="min-w-0 flex-1">
                        <div className="flex items-start justify-between gap-2">
                          <label className="flex items-center gap-1.5 text-xs font-medium text-zinc-200 cursor-pointer">
                            <input
                              type="checkbox"
                              aria-label={`Select face ${item.face_id} from ${item.file_name}`}
                              checked={isSelected}
                              disabled={blocked}
                              onChange={() => toggleFaceSelection(item)}
                              className="h-3.5 w-3.5 accent-indigo-500 disabled:opacity-40"
                            />
                            <span className="truncate">{item.file_name}</span>
                          </label>
                        </div>

                        <div className="mt-1 text-[11px] text-zinc-500">
                          {item.taken_at ? item.taken_at.slice(0, 10) : item.effective_at.slice(0, 10)}
                        </div>

                        {item.similarity != null && (
                          <div className="mt-1 text-[11px] text-indigo-300">
                            Cosine {item.similarity.toFixed(2)}
                            {item.peak_similarity != null && item.peak_similarity !== item.similarity
                              ? ` · Peak ${item.peak_similarity.toFixed(2)}`
                              : ""}
                          </div>
                        )}

                        {item.reason && (
                          <p className="mt-0.5 text-[10px] text-zinc-400 line-clamp-2">
                            {item.reason}
                          </p>
                        )}
                        {item.uncertainty_note && (
                          <p className="mt-1 text-[10px] text-amber-300/90">
                            {item.uncertainty_note}
                          </p>
                        )}
                        {item.disabled_reason && (
                          <p className="mt-1 text-[10px] text-rose-300/90">
                            {item.disabled_reason}
                          </p>
                        )}
                        {samePhotoSelectedElsewhere && (
                          <p className="mt-1 text-[10px] text-amber-300/90">
                            Another face from this photo is already selected.
                          </p>
                        )}
                      </div>
                    </div>

                    <div className="mt-3 flex flex-wrap items-center justify-between gap-1.5 border-t border-zinc-800/80 pt-2">
                      <button
                        type="button"
                        onClick={() => {
                          setFullImgFallback(false);
                          setFullPhotoCandidate(item);
                        }}
                        className="inline-flex items-center gap-1 rounded-md border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-200 hover:bg-zinc-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400 cursor-pointer"
                      >
                        <Eye className="h-3 w-3" />
                        View photo
                      </button>

                      {targetId != null && (
                        <div className="flex items-center gap-1.5">
                          <button
                            type="button"
                            disabled={busyAction}
                            onClick={() => void handleDismissFace(item)}
                            className="inline-flex items-center gap-1 rounded-md border border-zinc-800 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200 cursor-pointer"
                          >
                            <Clock className="h-3 w-3" />
                            Later
                          </button>
                          <button
                            type="button"
                            disabled={busyAction}
                            onClick={() => void handleRejectFace(item)}
                            className="inline-flex items-center gap-1 rounded-md border border-rose-500/30 bg-rose-950/30 px-2 py-1 text-[11px] text-rose-300 hover:bg-rose-900/40 cursor-pointer"
                          >
                            <UserX className="h-3 w-3" />
                            Not this person
                          </button>
                        </div>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {/* Browse All pagination */}
          {(mode === "all" || targetId == null) && data && data.total > BROWSE_PAGE_SIZE && (
            <div className="mt-4 flex items-center justify-between border-t border-zinc-800 pt-3 text-xs text-zinc-400">
              <span>
                Showing {data.offset + 1}–{Math.min(data.offset + items.length, data.total)} of{" "}
                {data.total}
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={offset === 0 || loading}
                  onClick={() => setOffset((o) => Math.max(0, o - BROWSE_PAGE_SIZE))}
                  className="inline-flex items-center gap-1 rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-xs text-zinc-200 hover:bg-zinc-800 disabled:opacity-40 cursor-pointer"
                >
                  <ChevronLeft className="h-3.5 w-3.5" />
                  Prev
                </button>
                <button
                  type="button"
                  disabled={offset + BROWSE_PAGE_SIZE >= data.total || loading}
                  onClick={() => setOffset((o) => o + BROWSE_PAGE_SIZE)}
                  className="inline-flex items-center gap-1 rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-xs text-zinc-200 hover:bg-zinc-800 disabled:opacity-40 cursor-pointer"
                >
                  Next
                  <ChevronRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Sticky Confirmation Footer */}
        {targetId != null && selectedFaceIds.length > 0 && (
          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-indigo-500/40 bg-zinc-900/95 px-5 py-3">
            <div className="text-xs text-zinc-200">
              {previewLoading ? (
                <span className="inline-flex items-center gap-1.5 text-zinc-400">
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-indigo-400" />
                  Calculating distinct-photo count...
                </span>
              ) : preview ? (
                <span>
                  Assign <strong>{preview.selected_face_count}</strong>{" "}
                  {preview.selected_face_count === 1 ? "face" : "faces"} to{" "}
                  <strong>{preview.target.name}</strong> · Distinct photos:{" "}
                  <strong>
                    {preview.current_photo_count} → {preview.new_distinct_photo_count}
                  </strong>{" "}
                  (+{preview.added_photo_count})
                </span>
              ) : (
                <span>{selectedFaceIds.length} selected</span>
              )}
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setSelectedFaceIds([])}
                disabled={busyAction}
                className="rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-300 hover:bg-zinc-800 cursor-pointer"
              >
                Clear Selection
              </button>
              <button
                type="button"
                disabled={busyAction || previewLoading || !preview}
                onClick={() => void handleConfirmAssign()}
                className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400 cursor-pointer"
              >
                {busyAction ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Check className="h-3.5 w-3.5" />
                )}
                Confirm Assignment
              </button>
            </div>
          </div>
        )}

        {/* Full-photo preview overlay with highlighted face bounding box */}
        {fullPhotoCandidate && (
          <div
            role="dialog"
            aria-modal="true"
            aria-label={`Full photo preview for ${fullPhotoCandidate.file_name}`}
            className="fixed inset-0 z-60 flex items-center justify-center bg-black/90 p-6"
            onClick={() => setFullPhotoCandidate(null)}
          >
            <div
              className="flex max-h-full max-w-4xl flex-col overflow-hidden rounded-2xl border border-zinc-800 bg-zinc-950 shadow-2xl"
              onClick={(e) => e.stopPropagation()}
            >
              <div className="flex items-center justify-between border-b border-zinc-800 px-4 py-2.5">
                <div className="text-xs text-zinc-200">
                  <span className="font-medium">{fullPhotoCandidate.file_name}</span> · Face #
                  {fullPhotoCandidate.face_id} highlighted
                </div>
                <button
                  type="button"
                  aria-label="Close photo preview"
                  onClick={() => setFullPhotoCandidate(null)}
                  className="rounded-lg p-1 text-zinc-400 hover:bg-zinc-800 hover:text-white cursor-pointer"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
              <div className="relative flex items-center justify-center overflow-auto bg-black p-4">
                <div className="relative inline-block max-h-[74vh]">
                  <img
                    src={`${baseUrl}${
                      fullImgFallback && fullPhotoCandidate.thumbnail_url
                        ? fullPhotoCandidate.thumbnail_url
                        : fullPhotoCandidate.full_url
                    }`}
                    alt={fullPhotoCandidate.file_name}
                    onError={() => {
                      if (!fullImgFallback && fullPhotoCandidate.thumbnail_url) {
                        setFullImgFallback(true);
                      }
                    }}
                    className="max-h-[72vh] max-w-full rounded object-contain"
                  />
                  <div
                    aria-label="Target face indicator"
                    style={{
                      left: `${fullPhotoCandidate.bbox_x1 * 100}%`,
                      top: `${fullPhotoCandidate.bbox_y1 * 100}%`,
                      width: `${(fullPhotoCandidate.bbox_x2 - fullPhotoCandidate.bbox_x1) * 100}%`,
                      height: `${(fullPhotoCandidate.bbox_y2 - fullPhotoCandidate.bbox_y1) * 100}%`,
                    }}
                    className="pointer-events-none absolute rounded-md border-2 border-indigo-400 shadow-[0_0_0_2px_rgba(0,0,0,0.65)]"
                  />
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Rejected faces restore drawer */}
        {rejectionsOpen && (
          <div
            role="dialog"
            aria-modal="true"
            aria-label="Rejected faces for target profile"
            className="fixed inset-0 z-60 flex items-center justify-center bg-black/80 p-4"
            onClick={() => setRejectionsOpen(false)}
          >
            <div
              className="flex max-h-[80vh] w-full max-w-xl flex-col overflow-hidden rounded-2xl border border-zinc-800 bg-zinc-950 shadow-2xl"
              onClick={(e) => e.stopPropagation()}
            >
              <div className="flex items-center justify-between border-b border-zinc-800 px-5 py-3">
                <h4 className="text-sm font-semibold text-zinc-100">
                  Rejected Unassigned Faces · {targetObj?.name}
                </h4>
                <button
                  type="button"
                  onClick={() => setRejectionsOpen(false)}
                  className="rounded-lg p-1 text-zinc-400 hover:bg-zinc-800 hover:text-white cursor-pointer"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
              <div className="flex-1 overflow-y-auto p-4">
                {rejectionsLoading ? (
                  <div className="flex items-center justify-center py-8">
                    <Loader2 className="h-5 w-5 animate-spin text-indigo-400" />
                  </div>
                ) : rejections.length === 0 ? (
                  <p className="py-8 text-center text-xs text-zinc-500">
                    No rejected faces for this profile.
                  </p>
                ) : (
                  <div className="space-y-2">
                    {rejections.map((rej) => (
                      <div
                        key={rej.id}
                        className="flex items-center justify-between gap-3 rounded-xl border border-zinc-800 bg-zinc-900/60 p-2.5"
                      >
                        <div className="flex items-center gap-3 min-w-0">
                          <img
                            src={`${baseUrl}${rej.face_url}`}
                            alt={`Rejected face ${rej.face_id}`}
                            className="h-11 w-11 rounded-lg object-cover ring-1 ring-zinc-700"
                          />
                          <div className="min-w-0">
                            <div className="truncate text-xs font-medium text-zinc-200">
                              {rej.file_name}
                            </div>
                            <div className="text-[11px] text-zinc-500">
                              Face #{rej.face_id} · {rej.created_at.slice(0, 10)}
                            </div>
                          </div>
                        </div>
                        <button
                          type="button"
                          disabled={busyAction}
                          onClick={() => void handleRestoreRejected(rej.id)}
                          className="inline-flex items-center gap-1 rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-xs text-zinc-200 hover:bg-zinc-800 cursor-pointer"
                        >
                          <Sparkles className="h-3 w-3" />
                          Restore
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
