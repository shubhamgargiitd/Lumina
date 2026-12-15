import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import {
  ArrowLeft,
  Check,
  FolderPlus,
  GitMerge,
  ImageOff,
  Layers,
  Loader2,
  MapPin,
  RotateCcw,
  Scissors,
  Sparkles,
  X,
} from "lucide-react";
import {
  editStack,
  fetchPhotos,
  fetchStackCovers,
  fetchStackReviewSuggestions,
  mergePhotosIntoStack,
  removeStackOutlier,
  resolveStackReviewSuggestion,
  searchPhotos,
  splitWrongStack,
  undoLastStackCorrection,
} from "../api/client";
import type {
  CoverCandidateScore,
  PhotoFilter,
  PhotoSummary,
  StackCoversCompareResponse,
  StackReviewSuggestion,
} from "../api/types";

import { gridLayout, observeGridWidth } from "./gridLayout";

const PAGE_SIZE = 120;

interface PhotoGridProps {
  grouped: boolean;
  onChange: () => void;
  baseUrl: string;
  filter: PhotoFilter;
  sort: "date_desc" | "date_asc";
  search: string;
  refreshKey: number;
  onAddFolder: () => void;
  onSelectPhoto: (
    photo: PhotoSummary,
    index: number,
    total: number,
    resolveAt: (index: number) => Promise<PhotoSummary | null>
  ) => void;
}

export function PhotoGrid({
  grouped,
  onChange,
  baseUrl,
  filter,
  sort,
  search,
  refreshKey,
  onAddFolder,
  onSelectPhoto,
}: PhotoGridProps) {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const [containerWidth, setContainerWidth] = useState(900);
  const [total, setTotal] = useState<number>(0);
  const [initialLoading, setInitialLoading] = useState<boolean>(true);
  const [, setItemsVersion] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  const [opened, setOpened] = useState<PhotoSummary | null>(null);
  const [only, setOnly] = useState(false);
  const [count, setCount] = useState(0);
  const stacksOnly = only && grouped;
  useEffect(() => {
    setOnly(false);
  }, [filter, grouped]);
  useEffect(() => {
    if (!grouped) return;
    let active = true;
    fetchPhotos(baseUrl, { filter, stacksOnly: true, sort, offset: 0, limit: 1 })
      .then(res => { if (active) setCount(res.total); })
      .catch(() => { if (active) setCount(0); });
    return () => { active = false; };
  }, [baseUrl, grouped, filter, sort, refreshKey]);
  const [saving, setSaving] = useState(false);
  const [problem, setProblem] = useState("");
  const [combineMode, setCombineMode] = useState(false);
  const [combineIds, setCombineIds] = useState<number[]>([]);
  const [canUndoStack, setCanUndoStack] = useState(false);
  const [reviewSuggestions, setReviewSuggestions] = useState<StackReviewSuggestion[]>([]);
  const [reviewOpen, setReviewOpen] = useState(false);
  const [coverData, setCoverData] = useState<StackCoversCompareResponse | null>(null);
  const [compareCoversOpen, setCompareCoversOpen] = useState(false);
  const returnTop = useRef(0);
  const restoreScroll = useRef(false);
  const stack = grouped ? opened : null;
  const stackId = stack?.stack_id ?? undefined;
  useEffect(() => {
    setOpened(null);
    setProblem("");
    setCombineMode(false);
    setCombineIds([]);
    setCoverData(null);
    setCompareCoversOpen(false);
  }, [filter, search, grouped]);

  useEffect(() => {
    if (!stackId) {
      setCoverData(null);
      return;
    }
    let active = true;
    fetchStackCovers(baseUrl, stackId)
      .then((res) => {
        if (active) setCoverData(res);
      })
      .catch(() => {
        if (active) setCoverData(null);
      });
    return () => {
      active = false;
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
    let active = true;
    fetchStackReviewSuggestions(baseUrl)
      .then((res) => {
        if (!active) return;
        setReviewSuggestions(res.items);
        setCanUndoStack(res.can_undo_correction);
      })
      .catch(() => {
        if (active) setReviewSuggestions([]);
      });
    return () => {
      active = false;
    };
  }, [baseUrl, grouped, refreshKey]);

  function back() {
    restoreScroll.current = true;
    setOpened(null);
    setProblem("");
  }
  async function update(change: {cover: number} | {expanded: boolean} | {resetCover: boolean}) {
    if (!stackId || saving) return;
    setSaving(true);
    try {
      await editStack(baseUrl, stackId, change);
      if ("expanded" in change) {
        back();
      }
      onChange();
    } catch (err) {
      setProblem(err instanceof Error ? err.message : "Could not update this stack.");
    } finally {
      setSaving(false);
    }
  }

  async function handleRemoveOutlier(photoId: number) {
    if (!stackId || saving) return;
    setSaving(true);
    setProblem("");
    try {
      await removeStackOutlier(baseUrl, stackId, photoId);
      back();
      onChange();
    } catch (err) {
      setProblem(err instanceof Error ? err.message : "Could not remove photo from stack.");
    } finally {
      setSaving(false);
    }
  }

  async function handleSplitStack() {
    if (!stackId || saving) return;
    setSaving(true);
    setProblem("");
    try {
      await splitWrongStack(baseUrl, stackId);
      back();
      onChange();
    } catch (err) {
      setProblem(err instanceof Error ? err.message : "Could not split stack.");
    } finally {
      setSaving(false);
    }
  }

  async function handleUndoStack() {
    if (saving) return;
    setSaving(true);
    setProblem("");
    try {
      await undoLastStackCorrection(baseUrl);
      if (stackId) back();
      onChange();
    } catch (err) {
      setProblem(err instanceof Error ? err.message : "Could not undo stack correction.");
    } finally {
      setSaving(false);
    }
  }

  async function handleCombineSelected() {
    if (combineIds.length < 2 || saving) return;
    setSaving(true);
    setProblem("");
    try {
      await mergePhotosIntoStack(baseUrl, { photoIds: combineIds, groupType: "similar_stack" });
      setCombineMode(false);
      setCombineIds([]);
      onChange();
    } catch (err) {
      setProblem(err instanceof Error ? err.message : "Could not combine selected photos.");
    } finally {
      setSaving(false);
    }
  }

  async function handleResolveSuggestion(sugId: number, action: "accept" | "dismiss" | "reject") {
    if (saving) return;
    setSaving(true);
    setProblem("");
    try {
      await resolveStackReviewSuggestion(baseUrl, sugId, action);
      onChange();
    } catch (err) {
      setProblem(err instanceof Error ? err.message : "Could not update stack suggestion.");
    } finally {
      setSaving(false);
    }
  }

  const itemsRef = useRef<Map<number, PhotoSummary>>(new Map());
  const requestedPagesRef = useRef<Set<number>>(new Set());
  const inFlightPromisesRef = useRef<Map<number, Promise<void>>>(new Map());

  const queryKey = useMemo(
    () =>
      JSON.stringify({
        baseUrl,
        filter,
        sort,
        search,
        refreshKey, attempt, grouped, stackId, stacksOnly,
      }),
    [baseUrl, filter, sort, search, refreshKey, attempt, grouped, stackId, stacksOnly]
  );
  const activeKeyRef = useRef(queryKey);
  activeKeyRef.current = queryKey;

  const observeGrid = useCallback((element: HTMLDivElement | null) => {
    scrollRef.current = element;
    if (!element) return;
    const disconnect = observeGridWidth(element, setContainerWidth);
    return () => {
      disconnect();
      scrollRef.current = null;
    };
  }, []);
  const { columns: columnCount, tileSize, gap } = gridLayout(containerWidth);
  const rowCount = Math.ceil(total / columnCount);

  const loadPage = useCallback(
    async (pageIndex: number, expectedKey: string) => {
      if (requestedPagesRef.current.has(pageIndex)) {
        return inFlightPromisesRef.current.get(pageIndex);
      }
      requestedPagesRef.current.add(pageIndex);

      const inFlight = inFlightPromisesRef.current;
      const promise = (async () => {
        try {
          const useSemanticSearch = Boolean(
            search.trim() || filter.date_from || filter.date_to
          );
          const res = useSemanticSearch
            ? await searchPhotos(baseUrl, {
                q: search,
                offset: pageIndex * PAGE_SIZE,
                limit: PAGE_SIZE,
                sort: search.trim() ? "relevance" : sort,
                filter,
              })
            : await fetchPhotos(baseUrl, {
                grouped, stackId, stacksOnly: stacksOnly && !stackId,
                offset: pageIndex * PAGE_SIZE,
                limit: PAGE_SIZE,
                sort,
                search,
                filter,
              });
          if (activeKeyRef.current !== expectedKey || inFlight !== inFlightPromisesRef.current) return;
          setTotal(res.total);
          res.items.forEach((item, i) => {
            itemsRef.current.set(res.offset + i, item);
          });
          setItemsVersion((v) => v + 1);
        } catch (err) {
          if (activeKeyRef.current === expectedKey && inFlight === inFlightPromisesRef.current) {
            setError(err instanceof Error ? err.message : "Could not load photos");
          }
        } finally {
          inFlight.delete(pageIndex);
          if (activeKeyRef.current === expectedKey && inFlight === inFlightPromisesRef.current) {
            setInitialLoading(false);
          }
        }
      })();

      inFlightPromisesRef.current.set(pageIndex, promise);
      return promise;
    },
    [baseUrl, filter, search, sort, grouped, stackId, stacksOnly]
  );

  // Reset cache and fetch page 0 when query changes
  useEffect(() => {
    itemsRef.current = new Map();
    requestedPagesRef.current = new Set();
    inFlightPromisesRef.current = new Map();
    setError(null);
    setTotal(0);
    setInitialLoading(true);
    setItemsVersion((v) => v + 1);
    if (scrollRef.current) {
      scrollRef.current.scrollTop = 0;
    }
    void loadPage(0, queryKey);
  }, [queryKey, loadPage]);

  const rowVirtualizer = useVirtualizer({
    count: rowCount,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => tileSize + gap,
    overscan: 4,
  });

  // Re-measure when columnCount or tileSize changes on resize
  useEffect(() => {
    rowVirtualizer.measure();
  }, [columnCount, tileSize, rowVirtualizer]);

  const virtualRows = rowVirtualizer.getVirtualItems();
  useEffect(() => {
    if (!stackId && total && !initialLoading && restoreScroll.current && scrollRef.current) {
      scrollRef.current.scrollTop = returnTop.current;
      restoreScroll.current = false;
    }
  }, [stackId, total, initialLoading]);

  // Lazily load pages covering currently visible virtual rows
  useEffect(() => {
    if (virtualRows.length === 0 || total === 0) return;
    const firstRow = virtualRows[0].index;
    const lastRow = virtualRows[virtualRows.length - 1].index;
    const startIdx = firstRow * columnCount;
    const endIdx = Math.min(total - 1, (lastRow + 1) * columnCount - 1);

    const startPage = Math.floor(startIdx / PAGE_SIZE);
    const endPage = Math.floor(endIdx / PAGE_SIZE);
    for (let p = startPage; p <= endPage; p += 1) {
      if (!requestedPagesRef.current.has(p)) {
        void loadPage(p, queryKey);
      }
    }
  }, [virtualRows, columnCount, total, queryKey, loadPage]);

  const resolveAt = useCallback(
    async (index: number): Promise<PhotoSummary | null> => {
      if (index < 0 || index >= total) return null;
      const existing = itemsRef.current.get(index);
      if (existing) return existing;
      const page = Math.floor(index / PAGE_SIZE);
      if (activeKeyRef.current !== queryKey) return null;
      await loadPage(page, queryKey);
      if (activeKeyRef.current !== queryKey) return null;
      return itemsRef.current.get(index) ?? null;
    },
    [total, loadPage, queryKey]
  );

  if (error || (stack && !initialLoading && total === 0)) {
    return <div role="alert" className="p-6 text-sm text-rose-300">
      {error || "Stack no longer available."} {stack && <button onClick={back}>Back to photos</button>}
      <button className="underline ml-2" onClick={() => setAttempt(n => n + 1)}>Retry</button>
    </div>;
  }

  if (initialLoading && total === 0) {
    return (
      <div className="flex h-full items-center justify-center gap-2 text-sm text-zinc-400">
        <Loader2 className="h-4 w-4 animate-spin text-indigo-400" />
        <span>Loading photos...</span>
      </div>
    );
  }

  if (!initialLoading && total === 0) {
    if (stacksOnly) return <div className="p-6 text-sm text-zinc-400">
      No collapsed stacks here. <button className="text-indigo-300 underline" onClick={() => setOnly(false)}>Show all photos</button>
    </div>;
    const hasFilter =
      filter.folder_id != null ||
      filter.person_id != null ||
      filter.trip_id != null ||
      Boolean(filter.category) ||
      filter.scene_cluster_id != null ||
      Boolean(filter.date_from) ||
      Boolean(filter.date_to) ||
      Boolean(search.trim());

    return (
      <div className="flex h-full flex-col items-center justify-center px-6 text-center">
        <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-zinc-900 text-zinc-500 ring-1 ring-zinc-800">
          <ImageOff className="h-7 w-7" />
        </div>
        <h2 className="text-base font-medium text-zinc-200">
          {hasFilter ? "No matching photos" : "Your photo gallery is empty"}
        </h2>
        <p className="mt-1 max-w-sm text-xs text-zinc-500">
          {hasFilter
            ? "Try clearing the active search or filter."
            : "Add a local folder to index photos, detect people, cluster trips, and organize scenes offline."}
        </p>
        {!hasFilter && (
          <button
            type="button"
            onClick={onAddFolder}
            className="mt-5 inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-medium text-white transition hover:bg-indigo-500 cursor-pointer"
          >
            <FolderPlus className="h-4 w-4" />
            Add Photo Folder
          </button>
        )}
      </div>
    );
  }

  return (
    <div className="flex h-full flex-col">
    {grouped && !stack && (count > 0 || stacksOnly || reviewSuggestions.length > 0 || canUndoStack || combineMode) &&
      <div className="flex flex-wrap items-center gap-2.5 px-6 pt-4 text-xs text-zinc-400">
        {count > 0 || stacksOnly ? (
          <button type="button" aria-pressed={stacksOnly} onClick={() => setOnly(v => !v)}
            className="inline-flex items-center gap-2 rounded-full bg-zinc-800 px-3 py-1.5 text-zinc-200 hover:bg-zinc-700 aria-pressed:bg-indigo-600 cursor-pointer">
            <Layers size={14} /> {stacksOnly ? "Show all photos" : count + (count === 1 ? " stack" : " stacks")}
          </button>
        ) : null}
        <button
          type="button"
          onClick={() => {
            setCombineMode((v) => !v);
            setCombineIds([]);
          }}
          className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 cursor-pointer ${
            combineMode
              ? "border-indigo-500 bg-indigo-600/20 text-indigo-200"
              : "border-zinc-700 bg-zinc-900 text-zinc-300 hover:bg-zinc-800"
          }`}
        >
          <GitMerge size={13} />
          {combineMode ? "Cancel combine" : "Combine photos"}
        </button>
        {combineMode && combineIds.length >= 2 && (
          <button
            type="button"
            disabled={saving}
            onClick={() => void handleCombineSelected()}
            className="inline-flex items-center gap-1.5 rounded-full bg-indigo-600 px-3 py-1.5 font-medium text-white hover:bg-indigo-500 cursor-pointer"
          >
            <Check size={13} />
            Combine {combineIds.length} selected
          </button>
        )}
        {reviewSuggestions.length > 0 && (
          <button
            type="button"
            onClick={() => setReviewOpen((o) => !o)}
            className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/40 bg-amber-950/30 px-3 py-1.5 text-amber-200 hover:bg-amber-900/40 cursor-pointer"
          >
            <Sparkles size={13} />
            {reviewSuggestions.length} uncertain match{reviewSuggestions.length === 1 ? "" : "es"}
          </button>
        )}
        {canUndoStack && (
          <button
            type="button"
            disabled={saving}
            onClick={() => void handleUndoStack()}
            className="inline-flex items-center gap-1.5 rounded-full border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-zinc-200 hover:bg-zinc-800 cursor-pointer"
          >
            <RotateCcw size={13} />
            Undo stack edit
          </button>
        )}
        {!combineMode && (count > 0 || stacksOnly) && (
          <span>{stacksOnly ? "Showing stacks only" : "Open a numbered photo to see every shot"}</span>
        )}
        {combineMode && (
          <span className="text-indigo-300">Select 2 or more photos to combine into one stack</span>
        )}
        {problem && <span role="alert" className="text-rose-300">{problem}</span>}
      </div>}
    {grouped && !stack && reviewOpen && reviewSuggestions.length > 0 && (
      <div className="mx-6 mt-3 rounded-xl border border-amber-500/30 bg-zinc-900/90 p-3 text-xs">
        <div className="mb-2 flex items-center justify-between">
          <span className="font-medium text-amber-200">
            Uncertain stack suggestions (kept ungrouped until confirmed)
          </span>
          <button type="button" onClick={() => setReviewOpen(false)} className="text-zinc-400 hover:text-white cursor-pointer">
            <X size={14} />
          </button>
        </div>
        <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
          {reviewSuggestions.map((sug) => (
            <div key={sug.id} className="flex items-center justify-between gap-2 rounded-lg border border-zinc-800 bg-zinc-950/70 p-2">
              <div className="flex items-center gap-2 min-w-0">
                <img src={`${baseUrl}${sug.left_thumbnail_url}`} alt={sug.left_file_name} className="h-10 w-10 rounded object-cover" />
                <img src={`${baseUrl}${sug.right_thumbnail_url}`} alt={sug.right_file_name} className="h-10 w-10 rounded object-cover" />
                <div className="min-w-0">
                  <div className="truncate font-medium text-zinc-200">{sug.left_file_name} & {sug.right_file_name}</div>
                  <div className="truncate text-[11px] text-zinc-400">{sug.reason}</div>
                </div>
              </div>
              <div className="flex shrink-0 items-center gap-1">
                <button type="button" disabled={saving} onClick={() => void handleResolveSuggestion(sug.id, "accept")}
                  className="rounded bg-indigo-600 px-2 py-1 text-[11px] text-white hover:bg-indigo-500 cursor-pointer">Combine</button>
                <button type="button" disabled={saving} onClick={() => void handleResolveSuggestion(sug.id, "reject")}
                  className="rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-300 hover:bg-zinc-800 cursor-pointer">Separate</button>
                <button type="button" disabled={saving} onClick={() => void handleResolveSuggestion(sug.id, "dismiss")}
                  className="rounded px-1.5 py-1 text-[11px] text-zinc-500 hover:text-zinc-200 cursor-pointer">Later</button>
              </div>
            </div>
          ))}
        </div>
      </div>
    )}
    {stack && <div className="flex flex-wrap items-center gap-3 border-b border-zinc-800 px-6 py-3 text-sm">
      <button onClick={back} className="flex items-center gap-2 text-indigo-300 hover:text-white cursor-pointer">
        <ArrowLeft size={16}/> Photos
      </button>
      <strong>{stack.stack_kind === "exact" ? "Exact copies" : stack.stack_kind === "near_duplicate" ? "Edited copies" : "Similar shots"}</strong>
      <span className="text-zinc-400">{total} photos</span>
      {stack.stack_reason && (
        <span className="rounded-md bg-zinc-900 px-2 py-0.5 text-xs text-zinc-400 ring-1 ring-zinc-800">
          {stack.stack_reason}
        </span>
      )}
      <span role="alert" className="text-rose-300">{problem}</span>
      <div className="ml-auto flex flex-wrap items-center gap-2">
        {coverData && coverData.items.length > 0 && (
          <button
            type="button"
            onClick={() => setCompareCoversOpen((v) => !v)}
            className="inline-flex items-center gap-1 rounded-lg border border-indigo-500/40 bg-indigo-950/30 px-2.5 py-1.5 text-xs text-indigo-200 hover:bg-indigo-900/40 cursor-pointer"
          >
            <Sparkles size={13} /> {compareCoversOpen ? "Hide comparison" : "Compare covers"}
          </button>
        )}
        {coverData?.has_manual_override && (
          <button
            type="button"
            disabled={saving}
            onClick={() => void update({ resetCover: true })}
            className="inline-flex items-center gap-1 rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-xs text-zinc-200 hover:bg-zinc-800 cursor-pointer"
          >
            <RotateCcw size={13} /> Reset cover
          </button>
        )}
        {canUndoStack && (
          <button type="button" disabled={saving} onClick={() => void handleUndoStack()}
            className="inline-flex items-center gap-1 rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-xs text-zinc-200 hover:bg-zinc-800 cursor-pointer">
            <RotateCcw size={13} /> Undo
          </button>
        )}
        <button type="button" disabled={saving} onClick={() => void handleSplitStack()}
          className="inline-flex items-center gap-1 rounded-lg border border-rose-500/30 bg-rose-950/30 px-2.5 py-1.5 text-xs text-rose-200 hover:bg-rose-900/40 cursor-pointer">
          <Scissors size={13} /> Split stack
        </button>
        <button className="rounded-lg bg-zinc-800 px-3 py-1.5 text-xs hover:bg-zinc-700 cursor-pointer"
          disabled={saving} onClick={() => void update({expanded: !stack.expanded})}>
          {stack.expanded ? "Regroup" : "Ungroup"}
        </button>
      </div>
    </div>}
    {stack && compareCoversOpen && coverData && (
      <div className="mx-6 mt-3 rounded-xl border border-indigo-500/30 bg-zinc-900/90 p-3 text-xs">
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
                  onClick={() => void update({ cover: cand.photo_id })}
                  className="shrink-0 rounded bg-zinc-800 px-2 py-1 text-[11px] text-zinc-200 hover:bg-indigo-600 cursor-pointer"
                >
                  Pin
                </button>
              )}
            </div>
          ))}
        </div>
      </div>
    )}
    <div ref={observeGrid} className="min-h-0 flex-1 w-full overflow-y-auto px-6 py-5">
      <div
        className="relative w-full"
        style={{ height: `${rowVirtualizer.getTotalSize()}px` }}
      >
        {virtualRows.map((virtualRow) => {
          const startIdx = virtualRow.index * columnCount;
          return (
            <div
              key={virtualRow.key}
              className="absolute top-0 left-0 grid w-full"
              style={{
                gridTemplateColumns: `repeat(${columnCount}, minmax(0, 1fr))`,
                height: `${tileSize}px`,
                gap: `${gap}px`,
                transform: `translateY(${virtualRow.start}px)`,
              }}
            >
              {Array.from({ length: columnCount }).map((_, colIdx) => {
                const itemIdx = startIdx + colIdx;
                if (itemIdx >= total) return null;
                const photo = itemsRef.current.get(itemIdx);

                if (!photo) {
                  return (
                    <div
                      key={itemIdx}
                      style={{ height: `${tileSize}px` }}
                      className="w-full animate-pulse rounded-xl bg-zinc-900/90 ring-1 ring-zinc-800/60"
                    />
                  );
                }

                const isStack = !stack && photo.stack_id && (photo.stack_size ?? 0) > 1;
                const isCombinedSelected = combineMode && combineIds.includes(photo.id);
                return (
                  <div key={photo.id} className="relative">
                  <button
                    type="button"
                    onClick={() => {
                      if (combineMode && !stack) {
                        setCombineIds((prev) =>
                          prev.includes(photo.id)
                            ? prev.filter((id) => id !== photo.id)
                            : [...prev, photo.id]
                        );
                        return;
                      }
                      if (isStack && !photo.expanded) {
                        returnTop.current = scrollRef.current?.scrollTop ?? 0;
                        setOpened(photo);
                      } else onSelectPhoto(photo, itemIdx, total, resolveAt);
                    }}
                    style={{ height: `${tileSize}px` }}
                    className={`group relative w-full overflow-hidden rounded-xl bg-zinc-900 ring-1 transition focus:outline-none focus:ring-2 focus:ring-indigo-500 cursor-pointer ${
                      isCombinedSelected
                        ? "ring-2 ring-indigo-400"
                        : "ring-zinc-800/80 hover:ring-indigo-400/60"
                    }`}
                  >
                    <img
                      src={`${baseUrl}${photo.thumbnail_url}`}
                      alt={photo.file_name}
                      loading="lazy"
                      decoding="async"
                      className="h-full w-full object-cover transition duration-300 group-hover:scale-[1.04]"
                    />
                    <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-black/70 via-transparent to-transparent opacity-0 transition group-hover:opacity-100" />
                    <div className="pointer-events-none absolute inset-x-2 bottom-2 flex items-center justify-between gap-1 opacity-0 transition group-hover:opacity-100">
                      <span className="truncate text-[11px] font-medium text-zinc-100">
                        {photo.scene_category || photo.file_name}
                      </span>
                      {photo.gps_lat != null && (
                        <MapPin className="h-3.5 w-3.5 shrink-0 text-sky-300" />
                      )}
                    </div>
                  </button>
                  {isStack && <button type="button"
                    aria-label={photo.expanded ? "Manage separated photos" : "Open stack of " + photo.stack_size + " photos"}
                    onClick={() => {
                      returnTop.current = scrollRef.current?.scrollTop ?? 0;
                      setOpened(photo);
                    }}
                    className="absolute right-2 top-2 flex items-center gap-1.5 rounded-lg bg-black/75 px-2 py-1 text-xs font-semibold text-white ring-1 ring-white/20 hover:bg-indigo-600 cursor-pointer">
                    <Layers size={14}/> {photo.expanded ? "Regroup" : photo.stack_size}
                  </button>}
                  {stack && (() => {
                    const cInfo = coverByPhotoId.get(photo.id);
                    const isPinned = cInfo?.is_pinned_cover ?? false;
                    const isRec = cInfo?.is_recommended_cover ?? false;
                    const isCurrentCover = itemIdx === 0;
                    return (
                      <>
                        <div className="absolute top-2 right-2 flex items-center gap-1">
                          <button
                            type="button"
                            disabled={saving || isPinned || (isCurrentCover && !coverData?.has_manual_override)}
                            onClick={() => void update({cover: photo.id})}
                            className="flex items-center gap-1 rounded-lg bg-black/75 px-2 py-1 text-xs text-white hover:bg-indigo-600 disabled:bg-indigo-600 cursor-pointer"
                          >
                            {isPinned ? (
                              <><Check size={14}/> Pinned</>
                            ) : isCurrentCover ? (
                              <><Check size={14}/> Cover</>
                            ) : (
                              "Set cover"
                            )}
                          </button>
                          <button
                            type="button"
                            title="Remove from stack"
                            disabled={saving}
                            onClick={() => void handleRemoveOutlier(photo.id)}
                            className="rounded-lg bg-black/75 px-2 py-1 text-xs text-rose-200 hover:bg-rose-600 cursor-pointer"
                          >
                            Remove
                          </button>
                        </div>
                        {cInfo && (
                          <div className="pointer-events-none absolute inset-x-2 top-11 flex flex-wrap items-center gap-1">
                            {isRec && (
                              <span className="rounded bg-indigo-600/90 px-1.5 py-0.5 text-[10px] font-medium text-white">
                                Best shot
                              </span>
                            )}
                            {cInfo.reasons.slice(0, 2).map((r) => (
                              <span key={r} className="rounded bg-black/70 px-1.5 py-0.5 text-[10px] text-zinc-200">
                                {r}
                              </span>
                            ))}
                          </div>
                        )}
                      </>
                    );
                  })()}
                  </div>
                );
              })}
            </div>
          );
        })}
      </div>
    </div>
    </div>
  );
}
