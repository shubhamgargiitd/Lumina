import { useEffect, useMemo, useState } from "react";
import {
  editStack,
  fetchStackCovers,
  fetchStackReviewSuggestions,
  mergePhotosIntoStack,
  removeStackOutlier,
  resolveStackReviewSuggestion,
  splitWrongStack,
  undoLastStackCorrection,
} from "../api/client";
import type {
  CoverCandidateScore,
  StackCoversCompareResponse,
  StackReviewSuggestion,
} from "../api/types";
import { isAbortError } from "./progressUtils";

interface UseStackActionsArgs {
  baseUrl: string;
  grouped: boolean;
  stackId: string | undefined;
  refreshKey: number;
  onChange: () => void;
  onExitStack: () => void;
  onProblem: (message: string) => void;
}

export function useStackActions({
  baseUrl,
  grouped,
  stackId,
  refreshKey,
  onChange,
  onExitStack,
  onProblem,
}: UseStackActionsArgs) {
  const [saving, setSaving] = useState(false);
  const [canUndoStack, setCanUndoStack] = useState(false);
  const [reviewSuggestions, setReviewSuggestions] = useState<StackReviewSuggestion[]>([]);
  const [coverData, setCoverData] = useState<StackCoversCompareResponse | null>(null);

  useEffect(() => {
    if (!stackId) {
      setCoverData(null);
      return;
    }
    const controller = new AbortController();
    fetchStackCovers(baseUrl, stackId, controller.signal)
      .then((res) => {
        if (!controller.signal.aborted) setCoverData(res);
      })
      .catch((err) => {
        if (!controller.signal.aborted && !isAbortError(err)) setCoverData(null);
      });
    return () => {
      controller.abort();
    };
  }, [baseUrl, stackId, refreshKey]);

  const coverByPhotoId = useMemo(() => {
    const map = new Map<number, CoverCandidateScore>();
    for (const item of coverData?.items ?? []) {
      map.set(item.photo_id, item);
    }
    return map;
  }, [coverData]);

  useEffect(() => {
    if (!grouped) return;
    const controller = new AbortController();
    fetchStackReviewSuggestions(baseUrl, controller.signal)
      .then((res) => {
        if (controller.signal.aborted) return;
        setReviewSuggestions(res.items);
        setCanUndoStack(res.can_undo_correction);
      })
      .catch((err) => {
        if (!controller.signal.aborted && !isAbortError(err)) setReviewSuggestions([]);
      });
    return () => {
      controller.abort();
    };
  }, [baseUrl, grouped, refreshKey]);

  async function updateStack(
    change: { cover: number } | { expanded: boolean } | { resetCover: boolean }
  ) {
    if (!stackId || saving) return;
    setSaving(true);
    try {
      await editStack(baseUrl, stackId, change);
      if ("expanded" in change) {
        onExitStack();
      }
      onChange();
    } catch (err) {
      onProblem(err instanceof Error ? err.message : "Could not update this stack.");
    } finally {
      setSaving(false);
    }
  }

  async function handleRemoveOutlier(photoId: number) {
    if (!stackId || saving) return;
    setSaving(true);
    onProblem("");
    try {
      await removeStackOutlier(baseUrl, stackId, photoId);
      onExitStack();
      onChange();
    } catch (err) {
      onProblem(err instanceof Error ? err.message : "Could not remove photo from stack.");
    } finally {
      setSaving(false);
    }
  }

  async function handleSplitStack() {
    if (!stackId || saving) return;
    setSaving(true);
    onProblem("");
    try {
      await splitWrongStack(baseUrl, stackId);
      onExitStack();
      onChange();
    } catch (err) {
      onProblem(err instanceof Error ? err.message : "Could not split stack.");
    } finally {
      setSaving(false);
    }
  }

  async function handleUndoStack() {
    if (saving) return;
    setSaving(true);
    onProblem("");
    try {
      await undoLastStackCorrection(baseUrl);
      if (stackId) onExitStack();
      onChange();
    } catch (err) {
      onProblem(err instanceof Error ? err.message : "Could not undo stack correction.");
    } finally {
      setSaving(false);
    }
  }

  async function handleCombineIds(combineIds: number[], onSuccess: () => void) {
    if (combineIds.length < 2 || saving) return;
    setSaving(true);
    onProblem("");
    try {
      await mergePhotosIntoStack(baseUrl, { photoIds: combineIds, groupType: "similar_stack" });
      onSuccess();
      onChange();
    } catch (err) {
      onProblem(err instanceof Error ? err.message : "Could not combine selected photos.");
    } finally {
      setSaving(false);
    }
  }

  async function handleResolveSuggestion(
    sugId: number,
    action: "accept" | "dismiss" | "reject"
  ) {
    if (saving) return;
    setSaving(true);
    onProblem("");
    try {
      await resolveStackReviewSuggestion(baseUrl, sugId, action);
      onChange();
    } catch (err) {
      onProblem(err instanceof Error ? err.message : "Could not update stack suggestion.");
    } finally {
      setSaving(false);
    }
  }

  return {
    saving,
    canUndoStack,
    reviewSuggestions,
    coverData,
    setCoverData,
    coverByPhotoId,
    updateStack,
    handleRemoveOutlier,
    handleSplitStack,
    handleUndoStack,
    handleCombineIds,
    handleResolveSuggestion,
  };
}
