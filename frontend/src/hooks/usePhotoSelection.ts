import { useCallback, useEffect, useRef, useState } from "react";
import type { PhotoSummary } from "../api/types";
import { extendSelection, selectionLimit } from "../components/libraryUtils";

export function usePhotoSelection(
  queryKey: string, total: number, resolveAt: (index: number) => Promise<PhotoSummary | null>,
  reportError: (message: string) => void, blocked: boolean,
) {
  const [enabled, setEnabled] = useState(false);
  const [selected, setSelected] = useState(new Map<number, PhotoSummary>());
  const [pending, setPending] = useState(false);
  const anchor = useRef<number | null>(null);
  const revision = useRef(0);
  const active = useRef(queryKey);
  active.current = queryKey;

  const reset = useCallback(() => {
    revision.current++;
    setPending(false);
    setEnabled(false);
    anchor.current = null;
    setSelected(new Map());
  }, []);

  useEffect(() => {
    reset();
    return () => { revision.current++; };
  }, [queryKey, reset]);

  const range = useCallback(async (start: number, end: number, selectAll = false) => {
    if (pending || blocked) return;
    if (end - start + 1 > selectionLimit) {
      reportError(`Select up to ${selectionLimit.toLocaleString()} photos at once. Narrow the results or select a smaller range.`);
      return;
    }
    const token = ++revision.current;
    const collected: PhotoSummary[] = [];
    setPending(true);
    setEnabled(true);
    try {
      for (let i = start; i <= end; ++i) {
        const item = await resolveAt(i);
        if (revision.current !== token || active.current !== queryKey) return;
        if (!item) throw new Error("The photos changed while selecting. Try again.");
        collected.push(item);
      }
      setSelected(prev => extendSelection(selectAll ? new Map() : prev, collected));
    } catch (err) {
      if (revision.current === token) reportError(err instanceof Error ? err.message : "Could not select photos.");
    } finally {
      if (revision.current === token) setPending(false);
    }
  }, [pending, blocked, queryKey, resolveAt, reportError]);

  function toggle(photo: PhotoSummary, index: number, shift: boolean) {
    if (blocked || pending) return;
    reportError("");
    if (shift && anchor.current != null) {
      void range(Math.min(index, anchor.current), Math.max(index, anchor.current));
    } else {
      anchor.current = index;
      const remove = selected.has(photo.id);
      if (!remove && selected.size >= selectionLimit) {
        reportError(`Select up to ${selectionLimit.toLocaleString()} photos at once.`);
        return;
      }
      setEnabled(true);
      setSelected(prev => extendSelection(prev, [photo], remove));
    }
  }

  const all = useCallback(() => {
    reportError("");
    if (selected.size === total) {
      setSelected(new Map());
      anchor.current = null;
    } else if (total) void range(0, total - 1, true);
  }, [selected.size, total, reportError, range]);

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (e.defaultPrevented || blocked || document.querySelector("dialog[open], [aria-modal=true]") ||
        (e.target instanceof Element && e.target.closest("input, textarea, select, [contenteditable]"))) return;
      if (e.key === "Escape" && enabled && !document.querySelector('[data-gallery-menu] [aria-expanded="true"]')) {
        e.preventDefault();
        reportError("");
        reset();
      } else if (e.key.toLowerCase() === "a" && (e.ctrlKey || e.metaKey) && !e.altKey && total > 0) {
        e.preventDefault();
        if (!pending && selected.size !== total) all();
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [enabled, blocked, total, pending, selected.size, reportError, reset, all]);

  return { enabled, start: () => setEnabled(true), selected, all, pending, toggle, reset };
}
