import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Check,
  GitMerge,
  Images,
  Loader2,
  Pencil,
  RotateCcw,
  Sparkles,
  Trash2,
  User,
  UserCheck,
  UserPlus,
  UserSearch,
  UserX,
  X,
} from "lucide-react";
import {
  batchMergePeople,
  deletePairRejection,
  fetchPairRejections,
  fetchPersonFaces,
  previewBatchMerge,
  removePersonFace,
  setPersonAvatar,
  undoLastFaceAssignment,
  undoLastMerge,
} from "../api/client";
import type {
  BatchMergePreviewResponse,
  PairRejectionItem,
  PersonCluster,
  PersonFaceItem,
  UndoAssignmentInfo,
  UndoMergeInfo,
} from "../api/types";
import { MatchReviewModal } from "./MatchReviewModal";
import { PeopleSuggestions } from "./PeopleSuggestions";
import { UnassignedFacesModal } from "./UnassignedFacesModal";

const thresholds = [1, 3, 5, 10, 20, 50];
const frequencyKey = "lumina.people.minimumPhotos";

function initialMinimum() {
  try {
    const value = Number(localStorage.getItem(frequencyKey));
    if (thresholds.includes(value)) return value;
  } catch { /* Storage may be disabled in a private window. */ }
  return 5;
}

interface PeopleViewProps {
  baseUrl: string;
  people: PersonCluster[];
  unassignedFaces: number;
  membershipVersion?: number;
  canUndoMerge?: boolean;
  latestMerge?: UndoMergeInfo | null;
  canUndoAssignment?: boolean;
  latestAssignment?: UndoAssignmentInfo | null;
  unresolvedDecisions?: number;
  loading: boolean;
  onSelectPerson: (person: PersonCluster) => void;
  onRenamePerson: (personId: number, name: string) => Promise<void>;
  refreshKey?: number;
  onPeopleChanged: () => void;
}

export function PeopleView({
  baseUrl,
  people,
  unassignedFaces,
  membershipVersion,
  canUndoMerge = false,
  latestMerge = null,
  canUndoAssignment = false,
  latestAssignment = null,
  unresolvedDecisions = 0,
  loading,
  onSelectPerson,
  onRenamePerson,
  refreshKey = 0,
  onPeopleChanged,
}: PeopleViewProps) {
  const [editingId, setEditingId] = useState<number | null>(null);
  const [draftName, setDraftName] = useState("");
  const [mergeMode, setMergeMode] = useState(false);
  const [minimum, setMinimum] = useState(initialMinimum);
  const [pageSize, setPageSize] = useState(96);
  const visible = useMemo(() => mergeMode ? people :
    people.filter(p => p.is_user_named || p.photo_count >= minimum), [people, minimum, mergeMode]);
  const changeMinimum = (value: number) => {
    setMinimum(value);
    setPageSize(96);
    try { localStorage.setItem(frequencyKey, String(value)); } catch { /* Session only. */ }
  };
  const [selectedIds, setSelectedIds] = useState<number[]>([]);
  const [targetId, setTargetId] = useState<number | null>(null);
  const [preview, setPreview] = useState<BatchMergePreviewResponse | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [confirmConflict, setConfirmConflict] = useState(false);
  const [merging, setMerging] = useState(false);
  const [undoing, setUndoing] = useState(false);
  const [undoingAssign, setUndoingAssign] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  const [inspectPerson, setInspectPerson] = useState<PersonCluster | null>(null);
  const [faces, setFaces] = useState<PersonFaceItem[]>([]);
  const [facesLoading, setFacesLoading] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);

  const [reviewPerson, setReviewPerson] = useState<PersonCluster | null>(null);
  const [unassignedModalState, setUnassignedModalState] = useState<{
    open: boolean;
    targetId: number | null;
  }>({ open: false, targetId: null });
  const [rejectionsOpen, setRejectionsOpen] = useState(false);
  const [rejections, setRejections] = useState<PairRejectionItem[]>([]);
  const [rejectionsLoading, setRejectionsLoading] = useState(false);

  const previewSeqRef = useRef(0);

  const sourceIds = useMemo(
    () => selectedIds.filter((id) => id !== targetId),
    [selectedIds, targetId]
  );

  // Keep selection valid if people list refreshes
  useEffect(() => {
    if (!mergeMode) return;
    const validIds = new Set(people.map((p) => p.id));
    setSelectedIds((prev) => {
      const filtered = prev.filter((id) => validIds.has(id));
      return filtered.length === prev.length ? prev : filtered;
    });
    setTargetId((prev) => (prev !== null && validIds.has(prev) ? prev : null));
  }, [people, mergeMode]);

  useEffect(() => {
    if (targetId === null && selectedIds.length > 0) {
      setTargetId(selectedIds[0]);
    }
  }, [targetId, selectedIds]);

  // Fetch authoritative batch-merge preview (distinct photo union, sample faces, conflicts)
  useEffect(() => {
    const seq = ++previewSeqRef.current;
    setPreview(null);
    if (!mergeMode || targetId === null || sourceIds.length === 0) {
      setPreviewLoading(false);
      setConfirmConflict(false);
      return;
    }
    setPreviewLoading(true);
    setConfirmConflict(false);
    setActionError(null);

    void previewBatchMerge(baseUrl, targetId, sourceIds, membershipVersion)
      .then((res) => {
        if (previewSeqRef.current !== seq) return;
        setPreview(res);
      })
      .catch((err) => {
        if (previewSeqRef.current !== seq) return;
        setPreview(null);
        setActionError(err instanceof Error ? err.message : "Could not preview merge");
      })
      .finally(() => {
        if (previewSeqRef.current === seq) {
          setPreviewLoading(false);
        }
      });
  }, [baseUrl, mergeMode, targetId, sourceIds, membershipVersion]);

  const startEdit = (person: PersonCluster) => {
    setEditingId(person.id);
    setDraftName(person.name);
  };

  const commitEdit = async (personId: number) => {
    const trimmed = draftName.trim();
    if (!trimmed) {
      setEditingId(null);
      return;
    }
    try {
      await onRenamePerson(personId, trimmed);
      setEditingId(null);
      onPeopleChanged();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Could not rename this person");
    }
  };

  const exitMergeMode = () => {
    previewSeqRef.current += 1;
    setMergeMode(false);
    setSelectedIds([]);
    setTargetId(null);
    setPreview(null);
    setConfirmConflict(false);
    setActionError(null);
  };

  const toggleSelectPerson = (personId: number) => {
    setActionError(null);
    setSelectedIds((prev) => {
      if (prev.includes(personId)) {
        const next = prev.filter((id) => id !== personId);
        if (targetId === personId) {
          setTargetId(next.length > 0 ? next[0] : null);
        }
        return next;
      }
      if (targetId === null) {
        setTargetId(personId);
      }
      return [...prev, personId];
    });
  };

  const handleCardClick = (person: PersonCluster) => {
    if (!mergeMode) {
      onSelectPerson(person);
      return;
    }
    // Clicking an avatar or card in selection mode NEVER commits a merge
    toggleSelectPerson(person.id);
  };

  const handleConfirmBatchMerge = async () => {
    if (targetId === null || !preview || previewLoading || merging || sourceIds.length === 0) return;
    if (preview.target.id !== targetId || preview.sources.length !== sourceIds.length ||
        preview.sources.some(source => !sourceIds.includes(source.id))) return;
    if (preview?.requires_extra_confirmation && !confirmConflict) return;
    setMerging(true);
    setActionError(null);
    try {
      const res = await batchMergePeople(baseUrl, {
        targetId,
        sourceIds,
        expectedVersion: preview?.membership_version ?? membershipVersion,
        confirmCooccurrence: confirmConflict,
        confirmRejected: confirmConflict,
      });
      setStatusMessage(
        `Combined ${res.merged_sources_count + 1} profiles into ${res.name} (${res.photo_count} photos).`
      );
      exitMergeMode();
      onPeopleChanged();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Failed to merge selected profiles");
      onPeopleChanged();
    } finally {
      setMerging(false);
    }
  };

  const handleUndoMerge = async () => {
    setUndoing(true);
    setActionError(null);
    try {
      const res = await undoLastMerge(baseUrl, membershipVersion);
      setStatusMessage(
        `Undid merge and restored ${res.restored_count} profile${res.restored_count === 1 ? "" : "s"}.`
      );
      onPeopleChanged();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Could not undo merge");
      onPeopleChanged();
    } finally {
      setUndoing(false);
    }
  };

  const handleUndoAssignment = async () => {
    setUndoingAssign(true);
    setActionError(null);
    try {
      const res = await undoLastFaceAssignment(baseUrl, membershipVersion);
      setStatusMessage(
        `Undid face assignment and returned ${res.unassigned_count} face${res.unassigned_count === 1 ? "" : "s"} to unassigned.`
      );
      onPeopleChanged();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Could not undo face assignment");
      onPeopleChanged();
    } finally {
      setUndoingAssign(false);
    }
  };

  const openFacesModal = async (person: PersonCluster) => {
    setInspectPerson(person);
    setFaces([]);
    setFacesLoading(true);
    setActionError(null);
    try {
      const res = await fetchPersonFaces(baseUrl, person.id);
      setFaces(res.faces);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Failed to load faces");
    } finally {
      setFacesLoading(false);
    }
  };

  const handleSetAvatar = async (faceId: number) => {
    if (!inspectPerson) return;
    setActionError(null);
    try {
      await setPersonAvatar(baseUrl, inspectPerson.id, faceId);
      onPeopleChanged();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Failed to set avatar");
    }
  };

  const openRejectionsModal = async () => {
    setRejectionsOpen(true);
    setRejectionsLoading(true);
    setActionError(null);
    try {
      const res = await fetchPairRejections(baseUrl);
      setRejections(res.items);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Failed to load separated pairs");
    } finally {
      setRejectionsLoading(false);
    }
  };

  const handleDeleteRejection = async (rejectionId: number) => {
    setActionError(null);
    try {
      await deletePairRejection(baseUrl, rejectionId);
      setRejections((prev) => prev.filter((r) => r.id !== rejectionId));
      onPeopleChanged();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Failed to reverse decision");
    }
  };

  const openManualMergeFor = (initialTargetId: number) => {
    setStatusMessage(null);
    setActionError(null);
    setMergeMode(true);
    setSelectedIds([initialTargetId]);
    setTargetId(initialTargetId);
  };

  const handleRemoveFace = async (faceId: number) => {
    if (!inspectPerson) return;
    setActionError(null);
    try {
      await removePersonFace(baseUrl, inspectPerson.id, faceId);
      setFaces((prev) => prev.filter((f) => f.id !== faceId));
      onPeopleChanged();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Failed to remove face");
    }
  };

  if (loading && people.length === 0) {
    return (
      <div className="flex h-full items-center justify-center text-sm text-zinc-400">
        Loading people clusters...
      </div>
    );
  }

  if (people.length === 0) {
    return (
      <div className="flex h-full flex-col items-center justify-center px-6 text-center">
        <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-zinc-900 text-zinc-500 ring-1 ring-zinc-800">
          <User className="h-7 w-7" />
        </div>
        <h2 className="text-base font-medium text-zinc-200">
          No recurring people found yet
        </h2>
        <p className="mt-1 max-w-sm text-xs text-zinc-500">
          Check Settings &amp; Hardware for the optional face model. With it installed,
          people appear here after matching faces are found in at least two photos.
          {unassignedFaces > 0
            ? ` (${unassignedFaces} singleton face detections currently unassigned.)`
            : ""}
        </p>
        {unassignedFaces > 0 && (
          <button
            type="button"
            onClick={() => setUnassignedModalState({ open: true, targetId: null })}
            className="mt-4 inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-200 hover:bg-zinc-800 cursor-pointer"
          >
            <UserPlus className="h-3.5 w-3.5" />
            Unassigned Faces ({unassignedFaces})
          </button>
        )}
        {unassignedModalState.open && (
          <UnassignedFacesModal
            baseUrl={baseUrl}
            people={people}
            initialTargetId={unassignedModalState.targetId}
            membershipVersion={membershipVersion}
            refreshKey={refreshKey}
            onClose={() => setUnassignedModalState({ open: false, targetId: null })}
            onAssigned={(msg) => {
              setStatusMessage(msg);
              onPeopleChanged();
            }}
            onChanged={() => onPeopleChanged()}
          />
        )}
      </div>
    );
  }

  return (
    <div className="h-full overflow-y-auto p-6">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <div className="text-xs text-zinc-400">
          {visible.length === people.length ? people.length : `${visible.length} of ${people.length}`} people
          {unassignedFaces > 0 ? ` · ${unassignedFaces} unassigned faces` : ""}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {mergeMode && (
            <span className="text-xs text-indigo-300">
              {selectedIds.length === 0
                ? "Select the surviving profile first, then add profiles to merge"
                : sourceIds.length === 0
                ? "Select one or more profiles to merge into the target"
                : `${1 + sourceIds.length} selected (${sourceIds.length} into target)`}
            </span>
          )}
          {canUndoAssignment && !mergeMode && (
            <button
              type="button"
              disabled={undoingAssign}
              title={
                latestAssignment
                  ? `Undo latest face assignment to ${latestAssignment.target_name}`
                  : "Undo latest face assignment"
              }
              onClick={() => void handleUndoAssignment()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-200 transition hover:bg-zinc-800 disabled:opacity-50 cursor-pointer"
            >
              <RotateCcw className={`h-3.5 w-3.5 ${undoingAssign ? "animate-spin" : ""}`} />
              Undo Assignment
            </button>
          )}
          {canUndoMerge && !mergeMode && (
            <button
              type="button"
              disabled={undoing}
              title={
                latestMerge
                  ? `Undo latest merge into ${latestMerge.target_name}`
                  : "Undo latest merge"
              }
              onClick={() => void handleUndoMerge()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-200 transition hover:bg-zinc-800 disabled:opacity-50 cursor-pointer"
            >
              <RotateCcw className={`h-3.5 w-3.5 ${undoing ? "animate-spin" : ""}`} />
              Undo Merge
            </button>
          )}
          {!mergeMode && (
            <button
              type="button"
              onClick={() => setUnassignedModalState({ open: true, targetId: null })}
              className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-800 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-300 transition hover:bg-zinc-800 cursor-pointer"
            >
              <UserPlus className="h-3.5 w-3.5" />
              Unassigned Faces{unassignedFaces > 0 ? ` (${unassignedFaces})` : ""}
            </button>
          )}
          {!mergeMode && (
            <button
              type="button"
              onClick={() => void openRejectionsModal()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-800 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-300 transition hover:bg-zinc-800 cursor-pointer"
            >
              <UserX className="h-3.5 w-3.5" />
              Separated Pairs
            </button>
          )}
          <button
            type="button"
            disabled={merging}
            onClick={() => {
              if (mergeMode) {
                exitMergeMode();
              } else {
                setStatusMessage(null);
                setActionError(null);
                setMergeMode(true);
              }
            }}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition cursor-pointer ${
              mergeMode
                ? "border-indigo-500 bg-indigo-600/20 text-indigo-200"
                : "border-zinc-700 bg-zinc-900 text-zinc-200 hover:bg-zinc-800"
            }`}
          >
            <GitMerge className="h-3.5 w-3.5" />
            {mergeMode ? "Cancel Merge" : "Merge People"}
          </button>
        </div>
      </div>

      {unresolvedDecisions > 0 && (
        <div className="mb-4 flex items-center gap-2 rounded-lg border border-amber-500/30 bg-amber-950/30 px-3 py-2 text-xs text-amber-200">
          <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
          <span>
            {unresolvedDecisions} saved profile decision{unresolvedDecisions === 1 ? "" : "s"} could not match remaining photos and {unresolvedDecisions === 1 ? "is" : "are"} preserved for review.
          </span>
        </div>
      )}

      {statusMessage && (
        <div className="mb-4 flex items-center justify-between gap-2 rounded-lg border border-emerald-500/30 bg-emerald-950/30 px-3 py-2 text-xs text-emerald-200">
          <span>{statusMessage}</span>
          <div className="flex items-center gap-2">
            {canUndoMerge && (
              <button
                type="button"
                disabled={undoing}
                onClick={() => void handleUndoMerge()}
                className="inline-flex items-center gap-1 rounded bg-emerald-600/30 px-2 py-1 text-[11px] font-medium text-emerald-100 hover:bg-emerald-600/50 cursor-pointer"
              >
                <RotateCcw className="h-3 w-3" />
                Undo
              </button>
            )}
            <button
              type="button"
              onClick={() => setStatusMessage(null)}
              className="rounded p-0.5 text-emerald-300 hover:bg-emerald-900/50 cursor-pointer"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      )}

      {actionError && (
        <div
          role="alert"
          className="mb-4 flex items-center justify-between gap-2 rounded-lg bg-rose-950/50 px-3 py-2 text-xs text-rose-300 ring-1 ring-rose-500/30"
        >
          <span>{actionError}</span>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => {
                setActionError(null);
                onPeopleChanged();
              }}
              className="rounded bg-rose-900/60 px-2 py-0.5 text-[11px] font-medium text-rose-100 hover:bg-rose-800/80 cursor-pointer"
            >
              Refresh
            </button>
            <button
              type="button"
              onClick={() => setActionError(null)}
              className="rounded p-0.5 hover:bg-rose-900/50 cursor-pointer"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      )}

      {!mergeMode && (
        <div className="mb-4 flex flex-wrap items-center gap-3 text-xs text-zinc-400">
          <label className="flex items-center gap-2 text-zinc-200">
            Minimum appearances
            <select className="rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-2"
              aria-label="Minimum photos per person" value={minimum}
              onChange={event => changeMinimum(Number(event.target.value))}>
              {thresholds.map(n => <option key={n} value={n}>{n === 1 ? "All people" : `${n}+ photos`}</option>)}
            </select>
          </label>
          {minimum > 1 && <span>Named people always appear.</span>}
          {visible.length < people.length && (
            <button className="font-medium text-indigo-300 hover:underline" onClick={() => changeMinimum(1)}>
              Show all ({people.length - visible.length} hidden)
            </button>
          )}
        </div>
      )}
      {!mergeMode && !reviewPerson && !rejectionsOpen && people.length > 1 && visible.length > 0 && (
        <PeopleSuggestions baseUrl={baseUrl} people={people} minimum={minimum}
          version={membershipVersion} refreshKey={refreshKey} refresh={onPeopleChanged}
          review={(target, candidate) => {
            setStatusMessage(null);
            setActionError(null);
            setTargetId(target);
            setSelectedIds([target, candidate]);
            setMergeMode(true);
          }} />
      )}
      {visible.length === 0 && (
        <p className="py-10 text-center text-sm text-zinc-400">
          No one appears in {minimum} photos yet. Choose a lower minimum to see smaller groups.
        </p>
      )}

      {mergeMode && targetId !== null && sourceIds.length > 0 && (
        <div
          data-testid="merge-preview-panel"
          className="mb-6 rounded-2xl border border-indigo-500/40 bg-zinc-900/85 p-4 shadow-xl"
        >
          <div className="flex flex-wrap items-start justify-between gap-3 border-b border-zinc-800 pb-3">
            <div>
              <h3 className="text-sm font-semibold text-zinc-100">
                Confirm Merge into {preview?.target.name ?? people.find((p) => p.id === targetId)?.name}
              </h3>
              <p className="mt-0.5 text-xs text-zinc-400">
                {previewLoading
                  ? "Calculating distinct photos and checking conflicts..."
                  : preview
                  ? `Distinct-photo union: ${preview.distinct_photo_count} ${
                      preview.distinct_photo_count === 1 ? "photo" : "photos"
                    } (${preview.total_face_count} faces across ${1 + preview.sources.length} profiles)`
                  : "Review selected profiles before merging."}
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={exitMergeMode}
                disabled={merging}
                className="rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-300 hover:bg-zinc-800 cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={
                  merging ||
                  previewLoading ||
                  !preview ||
                  (preview.requires_extra_confirmation && !confirmConflict)
                }
                onClick={() => void handleConfirmBatchMerge()}
                className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-50 cursor-pointer"
              >
                {merging ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Check className="h-3.5 w-3.5" />}
                Confirm Merge
              </button>
            </div>
          </div>

          {preview && (
            <div className="mt-3 space-y-3">
              {/* Planned surviving profile */}
              <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/20 p-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2.5">
                    <div className="h-9 w-9 overflow-hidden rounded-full bg-zinc-800 ring-1 ring-emerald-400/50">
                      {preview.target.avatar_url ? (
                        <img
                          src={`${baseUrl}${preview.target.avatar_url}?v=${refreshKey}`}
                          alt={preview.target.name}
                          className="h-full w-full object-cover"
                        />
                      ) : (
                        <div className="flex h-full w-full items-center justify-center text-zinc-500">
                          <User className="h-4 w-4" />
                        </div>
                      )}
                    </div>
                    <div>
                      <div className="flex items-center gap-2 text-xs font-semibold text-zinc-100">
                        <span>{preview.target.name}</span>
                        <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] font-medium text-emerald-300">
                          Surviving Target
                        </span>
                      </div>
                      <div className="text-[11px] text-zinc-400">
                        {preview.target.photo_count} photos · {preview.target.face_count} faces
                      </div>
                    </div>
                  </div>
                </div>
                {preview.target.sample_faces.length > 0 && (
                  <div className="mt-2.5 flex flex-wrap gap-1.5">
                    {preview.target.sample_faces.map((sf) => (
                      <img
                        key={sf.id}
                        src={`${baseUrl}${sf.face_url}`}
                        alt={`Target face ${sf.id}`}
                        className="h-11 w-11 rounded-lg object-cover ring-1 ring-zinc-700"
                      />
                    ))}
                  </div>
                )}
              </div>

              {/* Profiles to merge into target */}
              <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
                {preview.sources.map((src) => (
                  <div
                    key={src.id}
                    className="rounded-xl border border-zinc-800 bg-zinc-950/70 p-3"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div>
                        <div className="text-xs font-medium text-zinc-200">{src.name}</div>
                        <div className="text-[11px] text-zinc-500">
                          {src.photo_count} photos · {src.face_count} faces
                        </div>
                      </div>
                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() => setTargetId(src.id)}
                          className="rounded border border-zinc-700 bg-zinc-900 px-2 py-0.5 text-[10px] text-zinc-300 hover:bg-zinc-800 cursor-pointer"
                        >
                          Make Target
                        </button>
                        <button
                          type="button"
                          onClick={() => toggleSelectPerson(src.id)}
                          className="rounded p-1 text-zinc-500 hover:bg-zinc-800 hover:text-zinc-200 cursor-pointer"
                          title="Remove from selection"
                        >
                          <X className="h-3 w-3" />
                        </button>
                      </div>
                    </div>
                    {src.sample_faces.length > 0 && (
                      <div className="mt-2 flex flex-wrap gap-1.5">
                        {src.sample_faces.map((sf) => (
                          <img
                            key={sf.id}
                            src={`${baseUrl}${sf.face_url}`}
                            alt={`Source face ${sf.id}`}
                            className="h-10 w-10 rounded-lg object-cover ring-1 ring-zinc-800"
                          />
                        ))}
                      </div>
                    )}
                  </div>
                ))}
              </div>

              {/* Extra confirmation if co-occurring or previously rejected */}
              {preview.requires_extra_confirmation && (
                <div className="rounded-xl border border-amber-500/40 bg-amber-950/30 p-3 text-xs text-amber-200">
                  <div className="flex items-start gap-2">
                    <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                    <div className="space-y-1">
                      <p className="font-medium">Conflict detected in selected profiles</p>
                      {preview.co_occurring_photo_count > 0 && (
                        <p className="text-[11px] text-amber-300/90">
                          {preview.co_occurring_photo_count} photo
                          {preview.co_occurring_photo_count === 1 ? "" : "s"} contain faces from more than one selected profile (
                          {preview.co_occurring_photos
                            .slice(0, 3)
                            .map((p) => p.file_name)
                            .join(", ")}
                          ). Two faces in the same photo usually belong to different people unless it is a reflection or collage.
                        </p>
                      )}
                      {preview.rejected_pair_count > 0 && (
                        <p className="text-[11px] text-amber-300/90">
                          Selection includes profiles previously marked as “Different people”.
                        </p>
                      )}
                      <label className="mt-2 flex items-center gap-2 text-[11px] text-amber-100 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={confirmConflict}
                          onChange={(e) => setConfirmConflict(e.target.checked)}
                          className="h-3.5 w-3.5 accent-amber-500"
                        />
                        Confirm combining despite co-occurring or previously separated faces
                      </label>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      )}

      <div className="grid grid-cols-2 gap-5 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6">
        {visible.slice(0, pageSize).map((person) => {
          const isEditing = editingId === person.id;
          const isSelected = selectedIds.includes(person.id);
          const isTarget = targetId === person.id;
          return (
            <div
              key={person.id}
              className={`group relative flex flex-col items-center rounded-2xl border p-4 transition ${
                isTarget
                  ? "border-emerald-500 bg-emerald-950/25 ring-1 ring-emerald-500/40"
                  : isSelected
                  ? "border-indigo-500 bg-indigo-950/30"
                  : "border-zinc-800/80 bg-zinc-900/50 hover:border-zinc-700 hover:bg-zinc-900"
              }`}
            >
              {mergeMode && isSelected && (
                <span
                  className={`absolute top-2 left-2 rounded-md px-1.5 py-0.5 text-[10px] font-semibold ${
                    isTarget
                      ? "bg-emerald-500/20 text-emerald-300"
                      : "bg-indigo-500/20 text-indigo-300"
                  }`}
                >
                  {isTarget ? "Target" : "Source"}
                </span>
              )}

              <button
                type="button"
                onClick={() => handleCardClick(person)}
                aria-label={mergeMode ? `Select ${person.name}` : `View photos of ${person.name}`}
                className="relative mb-3 aspect-square w-full max-w-28 overflow-hidden rounded-full bg-zinc-800 ring-2 ring-zinc-800 transition group-hover:ring-indigo-500/50 cursor-pointer"
              >
                {person.avatar_url ? (
                  <img
                    src={`${baseUrl}${person.avatar_url}?v=${refreshKey}`}
                    alt={person.name}
                    loading="lazy"
                    className="h-full w-full object-cover transition duration-300 group-hover:scale-105"
                  />
                ) : (
                  <div className="flex h-full w-full items-center justify-center text-zinc-500">
                    <User className="h-10 w-10" />
                  </div>
                )}
              </button>

              {isEditing ? (
                <div className="flex w-full items-center gap-1">
                  <input
                    autoFocus
                    value={draftName}
                    onChange={(e) => setDraftName(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") void commitEdit(person.id);
                      if (e.key === "Escape") setEditingId(null);
                    }}
                    className="min-w-0 flex-1 rounded-md border border-indigo-500/60 bg-zinc-950 px-2 py-1 text-center text-xs text-white outline-none"
                  />
                  <button
                    type="button"
                    onClick={() => void commitEdit(person.id)}
                    className="rounded p-1 text-emerald-400 hover:bg-zinc-800 cursor-pointer"
                  >
                    <Check className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={() => setEditingId(null)}
                    className="rounded p-1 text-zinc-400 hover:bg-zinc-800 cursor-pointer"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>
              ) : (
                <div className="flex max-w-full items-center gap-1">
                  <button
                    type="button"
                    onClick={() => handleCardClick(person)}
                    className="truncate text-sm font-medium text-zinc-100 hover:text-indigo-300 cursor-pointer"
                  >
                    {person.name}
                  </button>
                  {!mergeMode && (
                    <button
                      type="button"
                      title="Rename person"
                      onClick={() => startEdit(person)}
                      className="rounded p-1 text-zinc-500 opacity-0 transition hover:bg-zinc-800 hover:text-zinc-200 group-hover:opacity-100 cursor-pointer"
                    >
                      <Pencil className="h-3 w-3" />
                    </button>
                  )}
                </div>
              )}

              <div className="mt-1 flex flex-wrap items-center justify-center gap-1.5 text-[11px] text-zinc-500">
                <span>
                  {person.photo_count} {person.photo_count === 1 ? "photo" : "photos"}
                </span>
                {mergeMode && isSelected && !isTarget ? (
                  <button
                    type="button"
                    onClick={() => setTargetId(person.id)}
                    className="rounded bg-zinc-800 px-1.5 py-0.5 text-[10px] text-zinc-300 hover:bg-emerald-600/30 hover:text-emerald-200 cursor-pointer"
                  >
                    Set target
                  </button>
                ) : (
                  !mergeMode && (
                    <>
                      <button
                        type="button"
                        title={`Find matches for ${person.name}`}
                        onClick={() => setReviewPerson(person)}
                        className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] text-indigo-300 hover:bg-indigo-500/20 hover:text-indigo-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400 cursor-pointer"
                      >
                        <Sparkles className="h-3 w-3" />
                        Find matches
                      </button>
                      <button
                        type="button"
                        title={`Find missing photos for ${person.name}`}
                        onClick={() =>
                          setUnassignedModalState({ open: true, targetId: person.id })
                        }
                        className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] text-emerald-300 hover:bg-emerald-500/20 hover:text-emerald-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-400 cursor-pointer"
                      >
                        <UserSearch className="h-3 w-3" />
                        Missing photos
                      </button>
                      <button
                        type="button"
                        title="Manage faces & avatar"
                        onClick={() => void openFacesModal(person)}
                        className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200 cursor-pointer"
                      >
                        <Images className="h-3 w-3" />
                        Faces
                      </button>
                    </>
                  )
                )}
              </div>
            </div>
          );
        })}
      </div>

      {visible.length > pageSize && (
        <button className="mx-auto my-5 block rounded-lg border border-zinc-700 px-4 py-2 text-sm text-zinc-200 hover:bg-zinc-800"
          onClick={() => setPageSize(n => n + 96)}>
          Show more people ({visible.length - pageSize} remaining)
        </button>
      )}
      {inspectPerson && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm"
          onClick={() => setInspectPerson(null)}
        >
          <div
            className="flex max-h-[82vh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl border border-zinc-800 bg-zinc-950 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-zinc-800 px-5 py-3.5">
              <h3 className="text-sm font-semibold text-zinc-100">
                {inspectPerson.name} · Faces ({faces.length})
              </h3>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => {
                    const target = inspectPerson;
                    setInspectPerson(null);
                    setUnassignedModalState({ open: true, targetId: target.id });
                  }}
                  className="inline-flex items-center gap-1 rounded-lg bg-emerald-600/20 px-2.5 py-1 text-xs font-medium text-emerald-200 ring-1 ring-emerald-500/40 hover:bg-emerald-600/30 cursor-pointer"
                >
                  <UserSearch className="h-3.5 w-3.5" />
                  Find missing photos
                </button>
                <button
                  type="button"
                  onClick={() => {
                    const target = inspectPerson;
                    setInspectPerson(null);
                    setReviewPerson(target);
                  }}
                  className="inline-flex items-center gap-1 rounded-lg bg-indigo-600/20 px-2.5 py-1 text-xs font-medium text-indigo-200 ring-1 ring-indigo-500/40 hover:bg-indigo-600/30 cursor-pointer"
                >
                  <Sparkles className="h-3.5 w-3.5" />
                  Find matches
                </button>
                <button
                  type="button"
                  onClick={() => setInspectPerson(null)}
                  className="rounded-lg p-1 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100 cursor-pointer"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            </div>

            <div className="flex-1 overflow-y-auto p-5">
              {facesLoading ? (
                <div className="flex items-center justify-center py-10">
                  <Loader2 className="h-5 w-5 animate-spin text-indigo-400" />
                </div>
              ) : faces.length === 0 ? (
                <p className="text-center text-xs text-zinc-500 py-8">
                  No faces found for this person.
                </p>
              ) : (
                <div className="grid grid-cols-3 gap-3 sm:grid-cols-4">
                  {faces.map((face) => (
                    <div
                      key={face.id}
                      className="overflow-hidden rounded-xl border border-zinc-800 bg-zinc-900/60"
                    >
                      <div className="aspect-square bg-zinc-900">
                        {face.face_url || face.thumbnail_url ? (
                          <img
                            src={`${baseUrl}${face.face_url ?? face.thumbnail_url}`}
                            alt={`Face ${face.id}`}
                            className="h-full w-full object-cover"
                          />
                        ) : null}
                      </div>
                      <div className="flex items-center justify-between gap-1 p-1.5">
                        <button
                          type="button"
                          title="Set as cover avatar"
                          onClick={() => void handleSetAvatar(face.id)}
                          className="inline-flex flex-1 items-center justify-center gap-1 rounded bg-zinc-800 px-1.5 py-1 text-[10px] text-zinc-200 hover:bg-indigo-600 cursor-pointer"
                        >
                          <UserCheck className="h-3 w-3" />
                          Avatar
                        </button>
                        <button
                          type="button"
                          title="Remove misclassified face"
                          onClick={() => void handleRemoveFace(face.id)}
                          className="rounded bg-zinc-800 p-1 text-rose-400 hover:bg-rose-950 cursor-pointer"
                        >
                          <Trash2 className="h-3 w-3" />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {reviewPerson && (
        <MatchReviewModal
          baseUrl={baseUrl}
          person={reviewPerson}
          membershipVersion={membershipVersion}
          refreshKey={refreshKey}
          onClose={() => setReviewPerson(null)}
          onMerged={(msg) => {
            setReviewPerson(null);
            setStatusMessage(msg);
            onPeopleChanged();
          }}
          onChanged={() => onPeopleChanged()}
          onOpenManualMerge={(initialTargetId) => openManualMergeFor(initialTargetId)}
        />
      )}

      {unassignedModalState.open && (
        <UnassignedFacesModal
          baseUrl={baseUrl}
          people={people}
          initialTargetId={unassignedModalState.targetId}
          membershipVersion={membershipVersion}
          refreshKey={refreshKey}
          onClose={() => setUnassignedModalState({ open: false, targetId: null })}
          onAssigned={(msg) => {
            setStatusMessage(msg);
            onPeopleChanged();
          }}
          onChanged={() => onPeopleChanged()}
        />
      )}

      {rejectionsOpen && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Separated People Pairs"
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm"
          onClick={() => setRejectionsOpen(false)}
        >
          <div
            className="flex max-h-[80vh] w-full max-w-xl flex-col overflow-hidden rounded-2xl border border-zinc-800 bg-zinc-950 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-zinc-800 px-5 py-3.5">
              <h3 className="text-sm font-semibold text-zinc-100">
                Separated Pairs (“Different people”)
              </h3>
              <button
                type="button"
                onClick={() => setRejectionsOpen(false)}
                className="rounded-lg p-1 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100 cursor-pointer"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="flex-1 overflow-y-auto p-5">
              {rejectionsLoading ? (
                <div className="flex items-center justify-center py-8">
                  <Loader2 className="h-5 w-5 animate-spin text-indigo-400" />
                </div>
              ) : rejections.length === 0 ? (
                <p className="py-8 text-center text-xs text-zinc-500">
                  No profiles have been marked as different people.
                </p>
              ) : (
                <div className="space-y-2.5">
                  {rejections.map((rej) => (
                    <div
                      key={rej.id}
                      className="flex items-center justify-between gap-3 rounded-xl border border-zinc-800 bg-zinc-900/60 p-3 text-xs"
                    >
                      <div className="min-w-0">
                        <div className="truncate font-medium text-zinc-200">
                          {rej.person_a_name} ≠ {rej.person_b_name}
                        </div>
                        <div className="text-[11px] text-zinc-500">
                          Saved {new Date(rej.created_at).toLocaleDateString()}
                        </div>
                      </div>
                      <button
                        type="button"
                        onClick={() => void handleDeleteRejection(rej.id)}
                        className="shrink-0 rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-[11px] text-zinc-200 hover:bg-zinc-800 cursor-pointer"
                      >
                        Allow suggestions again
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
  );
}
