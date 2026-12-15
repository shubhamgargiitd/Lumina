import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowLeftRight,
  Check,
  Clock,
  GitMerge,
  Loader2,
  RefreshCw,
  Sparkles,
  User,
  UserX,
  X,
} from "lucide-react";
import {
  batchMergePeople,
  dismissPersonSuggestion,
  fetchPersonSuggestions,
  previewBatchMerge,
  rejectPersonSuggestion,
  restoreDismissedSuggestions,
} from "../api/client";
import type {
  BatchMergePreviewResponse,
  MatchCandidate,
  PersonCluster,
  PersonSuggestionsResponse,
} from "../api/types";

interface MatchReviewModalProps {
  baseUrl: string;
  person: PersonCluster;
  membershipVersion?: number;
  refreshKey?: number;
  onClose: () => void;
  onMerged: (message: string) => void;
  onChanged: () => void;
  onOpenManualMerge: (initialTargetId: number) => void;
}

export function MatchReviewModal({
  baseUrl,
  person,
  membershipVersion,
  refreshKey = 0,
  onClose,
  onMerged,
  onChanged,
  onOpenManualMerge,
}: MatchReviewModalProps) {
  const [data, setData] = useState<PersonSuggestionsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [retryTick, setRetryTick] = useState(0);

  const [focusedIndex, setFocusedIndex] = useState(0);
  const [selectedCandidateIds, setSelectedCandidateIds] = useState<number[]>([]);
  const [reviewing, setReviewing] = useState(false);
  const [survivingId, setSurvivingId] = useState<number>(person.id);
  const [preview, setPreview] = useState<BatchMergePreviewResponse | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [confirmConflict, setConfirmConflict] = useState(false);
  const [busyAction, setBusyAction] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);

  const reqSeqRef = useRef(0);
  const previewSeqRef = useRef(0);

  // Load ranked suggestions with stale-request cancellation
  useEffect(() => {
    const seq = ++reqSeqRef.current;
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    setData(null);
    setFocusedIndex(0);
    setSelectedCandidateIds([]);
    setReviewing(false);
    setSurvivingId(person.id);
    setPreview(null);

    void fetchPersonSuggestions(baseUrl, person.id, {
      limit: 5,
      signal: controller.signal,
    })
      .then((res) => {
        if (reqSeqRef.current !== seq || res.person_id !== person.id) return;
        setData(res);
      })
      .catch((err) => {
        if (controller.signal.aborted || reqSeqRef.current !== seq) return;
        setError(err instanceof Error ? err.message : "Could not compute match suggestions");
      })
      .finally(() => {
        if (reqSeqRef.current === seq) {
          setLoading(false);
        }
      });

    return () => {
      controller.abort();
    };
  }, [baseUrl, person.id, retryTick, membershipVersion]);

  const candidates: MatchCandidate[] = data?.candidates ?? [];
  const focusedCandidate: MatchCandidate | null =
    candidates[Math.min(focusedIndex, Math.max(0, candidates.length - 1))] ?? null;

  // Keyboard navigation inside Match Review dialog
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        if (reviewing) {
          setReviewing(false);
          setPreview(null);
          setActionError(null);
        } else {
          onClose();
        }
        return;
      }
      if (!reviewing && candidates.length > 0) {
        if (e.key === "ArrowDown") {
          e.preventDefault();
          setFocusedIndex((idx) => Math.min(candidates.length - 1, idx + 1));
        } else if (e.key === "ArrowUp") {
          e.preventDefault();
          setFocusedIndex((idx) => Math.max(0, idx - 1));
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [reviewing, candidates.length, onClose]);

  const activeMergePartnerIds =
    selectedCandidateIds.length > 0
      ? selectedCandidateIds
      : focusedCandidate
      ? [focusedCandidate.person_id]
      : [];

  const allInvolvedIds = [person.id, ...activeMergePartnerIds];

  // Load authoritative merge preview when user enters confirmation summary
  useEffect(() => {
    if (!reviewing || activeMergePartnerIds.length === 0) {
      setPreview(null);
      setPreviewLoading(false);
      return;
    }
    const targetId = allInvolvedIds.includes(survivingId) ? survivingId : person.id;
    const sourceIds = allInvolvedIds.filter((id) => id !== targetId);
    if (sourceIds.length === 0) return;

    const seq = ++previewSeqRef.current;
    setPreviewLoading(true);
    setConfirmConflict(false);
    setActionError(null);

    void previewBatchMerge(
      baseUrl,
      targetId,
      sourceIds,
      data?.membership_version ?? membershipVersion
    )
      .then((res) => {
        if (previewSeqRef.current !== seq) return;
        setPreview(res);
      })
      .catch((err) => {
        if (previewSeqRef.current !== seq) return;
        setPreview(null);
        setActionError(err instanceof Error ? err.message : "Could not load confirmation summary");
      })
      .finally(() => {
        if (previewSeqRef.current === seq) {
          setPreviewLoading(false);
        }
      });
  }, [
    reviewing,
    baseUrl,
    person.id,
    survivingId,
    selectedCandidateIds,
    focusedCandidate?.person_id,
    data?.membership_version,
    membershipVersion,
  ]);

  const toggleCheckedCandidate = (candId: number) => {
    setSelectedCandidateIds((prev) =>
      prev.includes(candId) ? prev.filter((id) => id !== candId) : [...prev, candId]
    );
  };

  const openConfirmationSummary = useCallback(
    (candidate: MatchCandidate) => {
      if (selectedCandidateIds.length === 0) {
        setSelectedCandidateIds([candidate.person_id]);
      } else if (!selectedCandidateIds.includes(candidate.person_id)) {
        setSelectedCandidateIds((prev) => [...prev, candidate.person_id]);
      }
      setSurvivingId(person.id);
      setActionError(null);
      setReviewing(true);
    },
    [selectedCandidateIds, person.id]
  );

  const handleReject = async (candidate: MatchCandidate) => {
    setBusyAction(true);
    setActionError(null);
    try {
      await rejectPersonSuggestion(
        baseUrl,
        person.id,
        candidate.person_id,
        data?.membership_version ?? membershipVersion
      );
      setSelectedCandidateIds((prev) => prev.filter((id) => id !== candidate.person_id));
      onChanged();
      setRetryTick((t) => t + 1);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Failed to save rejection");
    } finally {
      setBusyAction(false);
    }
  };

  const handleLater = async (candidate: MatchCandidate) => {
    setBusyAction(true);
    setActionError(null);
    try {
      await dismissPersonSuggestion(
        baseUrl,
        person.id,
        candidate.person_id,
        data?.membership_version ?? membershipVersion
      );
      setSelectedCandidateIds((prev) => prev.filter((id) => id !== candidate.person_id));
      setRetryTick((t) => t + 1);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Failed to dismiss suggestion");
    } finally {
      setBusyAction(false);
    }
  };

  const handleRestoreDismissed = async () => {
    setBusyAction(true);
    setActionError(null);
    try {
      await restoreDismissedSuggestions(baseUrl, person.id);
      setRetryTick((t) => t + 1);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Could not restore dismissed suggestions");
    } finally {
      setBusyAction(false);
    }
  };

  const handleConfirmMerge = async () => {
    if (!preview) return;
    if (preview.requires_extra_confirmation && !confirmConflict) return;
    const targetId = preview.target.id;
    const sourceIds = preview.sources.map((s) => s.id);
    setBusyAction(true);
    setActionError(null);
    try {
      const res = await batchMergePeople(baseUrl, {
        targetId,
        sourceIds,
        expectedVersion: preview.membership_version,
        confirmCooccurrence: confirmConflict,
        confirmRejected: confirmConflict,
      });
      onMerged(
        `Combined ${res.merged_sources_count + 1} profiles into ${res.name} (${res.photo_count} photos).`
      );
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Failed to merge selected profiles");
      onChanged();
    } finally {
      setBusyAction(false);
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`Find matches for ${person.name}`}
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="flex max-h-[88vh] w-full max-w-4xl flex-col overflow-hidden rounded-2xl border border-zinc-800 bg-zinc-950 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between border-b border-zinc-800 px-5 py-3.5">
          <div className="flex items-center gap-2.5 min-w-0">
            <Sparkles className="h-4 w-4 shrink-0 text-indigo-400" />
            <div className="min-w-0">
              <h3 className="truncate text-sm font-semibold text-zinc-100">
                {reviewing ? `Confirm Match for ${person.name}` : `Find Matches · ${person.name}`}
              </h3>
              <p className="text-[11px] text-zinc-500">
                Explicit confirmation required before any merge · Arrow keys navigate, Esc closes
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                onClose();
                onOpenManualMerge(person.id);
              }}
              className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-xs text-zinc-300 hover:bg-zinc-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400 cursor-pointer"
            >
              <GitMerge className="h-3.5 w-3.5" />
              Select Manually
            </button>
            <button
              type="button"
              aria-label="Close match review"
              onClick={onClose}
              className="rounded-lg p-1.5 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400 cursor-pointer"
            >
              <X className="h-4 w-4" />
            </button>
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

          {loading ? (
            <div className="flex flex-col items-center justify-center gap-3 py-16 text-xs text-zinc-400">
              <Loader2 className="h-6 w-6 animate-spin text-indigo-400" />
              <span>Comparing multiple face appearances for {person.name}...</span>
            </div>
          ) : error ? (
            <div role="alert" className="rounded-xl border border-rose-500/30 bg-rose-950/30 p-5 text-center">
              <p className="text-sm font-medium text-rose-200">Could not load suggestions</p>
              <p className="mt-1 text-xs text-rose-300/90">{error}</p>
              <div className="mt-4 flex flex-wrap items-center justify-center gap-2">
                <button
                  type="button"
                  onClick={() => setRetryTick((t) => t + 1)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-100 hover:bg-zinc-700 cursor-pointer"
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                  Retry
                </button>
                <button
                  type="button"
                  onClick={() => {
                    onClose();
                    onOpenManualMerge(person.id);
                  }}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500 cursor-pointer"
                >
                  <GitMerge className="h-3.5 w-3.5" />
                  Use Manual Merge People
                </button>
              </div>
            </div>
          ) : candidates.length === 0 ? (
            <div className="flex flex-col items-center justify-center py-12 text-center">
              <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl bg-zinc-900 text-zinc-500 ring-1 ring-zinc-800">
                <User className="h-6 w-6" />
              </div>
              <p className="text-sm font-medium text-zinc-200">
                No likely matches found for {person.name}
              </p>
              <p className="mt-1 max-w-md text-xs text-zinc-500">
                Only profiles with consistent multi-photo face similarity and no co-occurrence or prior rejection appear here. You can still select any profile manually.
              </p>
              <div className="mt-4 flex flex-wrap items-center justify-center gap-2">
                {(data?.dismissed_count ?? 0) > 0 && (
                  <button
                    type="button"
                    disabled={busyAction}
                    onClick={() => void handleRestoreDismissed()}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-200 hover:bg-zinc-800 cursor-pointer"
                  >
                    <Clock className="h-3.5 w-3.5" />
                    Show {data?.dismissed_count} snoozed
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => {
                    onClose();
                    onOpenManualMerge(person.id);
                  }}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500 cursor-pointer"
                >
                  <GitMerge className="h-3.5 w-3.5" />
                  Open Merge People
                </button>
              </div>
            </div>
          ) : reviewing ? (
            /* Explicit Confirmation Summary */
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-indigo-500/30 bg-indigo-950/20 p-4">
                <div>
                  <h4 className="text-sm font-semibold text-white">
                    {previewLoading
                      ? "Preparing confirmation summary..."
                      : preview
                      ? `Combine ${1 + preview.sources.length} profiles into ${preview.target.name}`
                      : "Confirmation Summary"}
                  </h4>
                  {preview && (
                    <p className="mt-0.5 text-xs text-indigo-200/80">
                      Distinct-photo union: {preview.distinct_photo_count}{" "}
                      {preview.distinct_photo_count === 1 ? "photo" : "photos"} ({preview.total_face_count} faces)
                    </p>
                  )}
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      setReviewing(false);
                      setPreview(null);
                    }}
                    disabled={busyAction}
                    className="rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-300 hover:bg-zinc-800 cursor-pointer"
                  >
                    Back
                  </button>
                  <button
                    type="button"
                    disabled={
                      busyAction ||
                      previewLoading ||
                      !preview ||
                      (preview.requires_extra_confirmation && !confirmConflict)
                    }
                    onClick={() => void handleConfirmMerge()}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-50 cursor-pointer"
                  >
                    {busyAction ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Check className="h-3.5 w-3.5" />}
                    Confirm Merge
                  </button>
                </div>
              </div>

              {preview && (
                <>
                  {/* Surviving Target selector */}
                  <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-3">
                    <div className="mb-2 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
                      <ArrowLeftRight className="h-3.5 w-3.5" />
                      Choose surviving profile name & avatar
                    </div>
                    <div className="flex flex-wrap gap-2">
                      {[preview.target, ...preview.sources].map((prof) => {
                        const isKept = prof.id === preview.target.id;
                        return (
                          <button
                            key={prof.id}
                            type="button"
                            onClick={() => setSurvivingId(prof.id)}
                            className={`inline-flex items-center gap-2 rounded-lg border px-2.5 py-1.5 text-xs transition cursor-pointer ${
                              isKept
                                ? "border-emerald-500 bg-emerald-950/40 text-emerald-200"
                                : "border-zinc-700 bg-zinc-900 text-zinc-300 hover:bg-zinc-800"
                            }`}
                          >
                            <span>{prof.name}</span>
                            <span className="text-[10px] text-zinc-400">({prof.photo_count})</span>
                            {isKept && <Check className="h-3 w-3 text-emerald-400" />}
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  {/* Sample faces from surviving target and each source */}
                  <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                    {[preview.target, ...preview.sources].map((prof) => {
                      const isTarget = prof.id === preview.target.id;
                      return (
                        <div
                          key={prof.id}
                          className={`rounded-xl border p-3 ${
                            isTarget
                              ? "border-emerald-500/40 bg-emerald-950/15"
                              : "border-zinc-800 bg-zinc-900/60"
                          }`}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-xs font-semibold text-zinc-100">{prof.name}</span>
                            <span className="text-[11px] text-zinc-400">
                              {isTarget ? "Surviving · " : "Merging · "}
                              {prof.photo_count} photos
                            </span>
                          </div>
                          <div className="mt-2 flex flex-wrap gap-1.5">
                            {prof.sample_faces.map((sf) => (
                              <img
                                key={sf.id}
                                src={`${baseUrl}${sf.face_url}`}
                                alt={`Face ${sf.id}`}
                                className="h-11 w-11 rounded-lg object-cover ring-1 ring-zinc-700"
                              />
                            ))}
                          </div>
                        </div>
                      );
                    })}
                  </div>

                  {preview.requires_extra_confirmation && (
                    <div className="rounded-xl border border-amber-500/40 bg-amber-950/30 p-3 text-xs text-amber-200">
                      <div className="flex items-start gap-2">
                        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                        <div>
                          <p className="font-medium">Extra confirmation required</p>
                          <p className="mt-0.5 text-[11px] text-amber-300/90">
                            Selected profiles share a photo or include a previously separated pair.
                          </p>
                          <label className="mt-2 flex items-center gap-2 text-[11px] text-amber-100 cursor-pointer">
                            <input
                              type="checkbox"
                              checked={confirmConflict}
                              onChange={(e) => setConfirmConflict(e.target.checked)}
                              className="h-3.5 w-3.5 accent-amber-500"
                            />
                            Confirm combining despite conflict
                          </label>
                        </div>
                      </div>
                    </div>
                  )}
                </>
              )}
            </div>
          ) : (
            /* Side-by-side ranked candidate review */
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
              {/* Ranked list (up to 5 candidates) */}
              <div className="space-y-2 lg:col-span-5">
                <div className="flex items-center justify-between text-[11px] text-zinc-400">
                  <span>{candidates.length} candidate{candidates.length === 1 ? "" : "s"}</span>
                  {selectedCandidateIds.length > 1 && (
                    <button
                      type="button"
                      onClick={() => {
                        setSurvivingId(person.id);
                        setReviewing(true);
                      }}
                      className="rounded-md bg-indigo-600 px-2 py-1 text-[11px] font-medium text-white hover:bg-indigo-500 cursor-pointer"
                    >
                      Review {selectedCandidateIds.length} Selected
                    </button>
                  )}
                </div>

                {candidates.map((cand, idx) => {
                  const isFocused = focusedCandidate?.person_id === cand.person_id;
                  const isChecked = selectedCandidateIds.includes(cand.person_id);
                  return (
                    <div
                      key={cand.person_id}
                      className={`rounded-xl border p-3 transition ${
                        isFocused
                          ? "border-indigo-500 bg-indigo-950/30"
                          : "border-zinc-800 bg-zinc-900/50 hover:border-zinc-700"
                      }`}
                    >
                      <div className="flex items-start gap-2.5">
                        <input
                          type="checkbox"
                          aria-label={`Select ${cand.name} to combine`}
                          checked={isChecked}
                          onChange={() => toggleCheckedCandidate(cand.person_id)}
                          className="mt-1 h-3.5 w-3.5 accent-indigo-500 cursor-pointer"
                        />
                        <button
                          type="button"
                          onClick={() => setFocusedIndex(idx)}
                          className="flex min-w-0 flex-1 items-center gap-2.5 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400 rounded cursor-pointer"
                        >
                          <div className="h-10 w-10 shrink-0 overflow-hidden rounded-full bg-zinc-800 ring-1 ring-zinc-700">
                            {cand.avatar_url ? (
                              <img
                                src={`${baseUrl}${cand.avatar_url}?v=${refreshKey}`}
                                alt={cand.name}
                                className="h-full w-full object-cover"
                              />
                            ) : (
                              <div className="flex h-full w-full items-center justify-center text-zinc-500">
                                <User className="h-4 w-4" />
                              </div>
                            )}
                          </div>
                          <div className="min-w-0 flex-1">
                            <div className="truncate text-xs font-semibold text-zinc-100">
                              {cand.name}
                            </div>
                            <div className="text-[11px] text-zinc-400">
                              {cand.photo_count} {cand.photo_count === 1 ? "photo" : "photos"} · Cosine similarity{" "}
                              {cand.similarity.toFixed(2)}
                            </div>
                          </div>
                        </button>
                      </div>

                      <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
                        <button
                          type="button"
                          disabled={busyAction}
                          onClick={() => openConfirmationSummary(cand)}
                          className="inline-flex items-center gap-1 rounded-md bg-indigo-600 px-2.5 py-1 text-[11px] font-medium text-white hover:bg-indigo-500 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-300 cursor-pointer"
                        >
                          <Check className="h-3 w-3" />
                          Review
                        </button>
                        <button
                          type="button"
                          disabled={busyAction}
                          onClick={() => void handleReject(cand)}
                          className="inline-flex items-center gap-1 rounded-md border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-300 hover:bg-rose-950/60 hover:text-rose-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-rose-400 cursor-pointer"
                        >
                          <UserX className="h-3 w-3" />
                          Different people
                        </button>
                        <button
                          type="button"
                          disabled={busyAction}
                          onClick={() => void handleLater(cand)}
                          className="inline-flex items-center gap-1 rounded-md border border-zinc-800 bg-zinc-950 px-2 py-1 text-[11px] text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-zinc-400 cursor-pointer"
                        >
                          <Clock className="h-3 w-3" />
                          Later
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>

              {/* Side-by-side detail comparison */}
              <div className="rounded-xl border border-zinc-800 bg-zinc-900/40 p-4 lg:col-span-7">
                {focusedCandidate ? (
                  <div className="space-y-4">
                    <div>
                      <div className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
                        Side-by-Side Comparison
                      </div>
                      <p className="mt-1 text-xs text-zinc-300">{focusedCandidate.reason}</p>
                      <p className="mt-0.5 text-[11px] text-zinc-500">
                        Multi-example cosine similarity: {focusedCandidate.similarity.toFixed(2)} (peak{" "}
                        {focusedCandidate.peak_similarity.toFixed(2)}) · {focusedCandidate.support_photos} supporting{" "}
                        {focusedCandidate.support_photos === 1 ? "photo" : "photos"}
                      </p>
                    </div>

                    <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                      {/* Selected person side */}
                      <div className="rounded-xl border border-zinc-800 bg-zinc-950/70 p-3">
                        <div className="mb-2 flex items-center justify-between">
                          <span className="truncate text-xs font-semibold text-zinc-100">{person.name}</span>
                          <span className="text-[11px] text-zinc-500">{person.photo_count} photos</span>
                        </div>
                        <div className="grid grid-cols-2 gap-2">
                          {focusedCandidate.target_sample_faces.map((sf) => (
                            <div key={sf.id} className="aspect-square overflow-hidden rounded-lg bg-zinc-900">
                              <img
                                src={`${baseUrl}${sf.face_url}`}
                                alt={`Sample face ${sf.id}`}
                                className="h-full w-full object-cover"
                              />
                            </div>
                          ))}
                        </div>
                      </div>

                      {/* Candidate side */}
                      <div className="rounded-xl border border-indigo-500/30 bg-zinc-950/70 p-3">
                        <div className="mb-2 flex items-center justify-between">
                          <span className="truncate text-xs font-semibold text-indigo-200">
                            {focusedCandidate.name}
                          </span>
                          <span className="text-[11px] text-zinc-500">
                            {focusedCandidate.photo_count} photos
                          </span>
                        </div>
                        <div className="grid grid-cols-2 gap-2">
                          {focusedCandidate.candidate_sample_faces.map((sf) => (
                            <div key={sf.id} className="aspect-square overflow-hidden rounded-lg bg-zinc-900">
                              <img
                                src={`${baseUrl}${sf.face_url}`}
                                alt={`Candidate face ${sf.id}`}
                                className="h-full w-full object-cover"
                              />
                            </div>
                          ))}
                        </div>
                      </div>
                    </div>
                  </div>
                ) : null}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
