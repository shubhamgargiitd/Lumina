import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import {
  Check,
  Heart,
  ImageOff,
  ScanSearch,
  Layers,
  Loader2,
  MapPin,
  RotateCcw,
  Sparkles,
  X,
} from "lucide-react";
import { fetchPhotos, searchPhotos } from "../api/client";
import type { PhotoFilter, PhotoSummary } from "../api/types";

import { isAbortError } from "../hooks/progressUtils";
import { usePhotoSelection } from "../hooks/usePhotoSelection";
import { useStackActions } from "../hooks/useStackActions";
import { ComparePhotos } from "./ComparePhotos";
import { EmptyGallery } from "./EmptyGallery";
import { Dialog } from "./LibraryDialogs";
import { GridToolbar, SelectionToolbar, type GridActions, type GridPreferences } from "./GridToolbar";
import { StackCoverComparePanel, StackHeaderBar, StackReviewPanel } from "./StackPanels";
import { displayDate, favoriteOf } from "./libraryUtils";
import { gridLayout, observeGridWidth } from "./gridLayout";

const PAGE_SIZE = 120;

interface PhotoGridProps {
  comparing: boolean;
  setComparing: (on: boolean) => void;
  controls: GridPreferences;
  actions: GridActions;
  refined: boolean;
  onClear: () => void;
  onLibrary: () => void;
  onChange: () => void;
  baseUrl: string;
  filter: PhotoFilter;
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
  comparing, setComparing,
  controls, actions, refined, onClear, onLibrary,
  onChange,
  baseUrl,
  filter,
  search,
  refreshKey,
  onAddFolder,
  onSelectPhoto,
}: PhotoGridProps) {
  const { grouped, sort, density } = controls;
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
  const [confirmCombine, setConfirmCombine] = useState(false);
  const [problem, setProblem] = useState("");
  const [reviewOpen, setReviewOpen] = useState(false);
  const [compareCoversOpen, setCompareCoversOpen] = useState(false);
  const returnTop = useRef(0);
  const restoreScroll = useRef(false);
  const stack = grouped ? opened : null;
  const stackId = stack?.stack_id ?? undefined;

  const back = useCallback(() => {
    restoreScroll.current = true;
    setOpened(null);
    setProblem("");
  }, []);

  const {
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
  } = useStackActions({
    baseUrl,
    grouped,
    stackId,
    refreshKey,
    onChange,
    onExitStack: back,
    onProblem: setProblem,
  });

  useEffect(() => {
    setOpened(null);
    setProblem("");
    setComparing(false);
    setCoverData(null);
    setCompareCoversOpen(false);
  }, [filter, search, grouped, setComparing, setCoverData]);

  async function handleCombineSelected() {
    const combineIds = Array.from(selection.selected.keys());
    if (combineIds.length < 2 || saving) return;
    setConfirmCombine(false);
    await handleCombineIds(combineIds, selection.reset);
  }

  const itemsRef = useRef<Map<number, PhotoSummary>>(new Map());
  const requestedPagesRef = useRef<Set<number>>(new Set());
  const inFlightPromisesRef = useRef<Map<number, Promise<void>>>(new Map());
  const queryAbortRef = useRef<AbortController | null>(null);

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
  const { columns: columnCount, tileSize, gap } = gridLayout(containerWidth, density);
  const rowCount = Math.ceil(total / columnCount);

  const loadPage = useCallback(
    async (pageIndex: number, expectedKey: string) => {
      if (requestedPagesRef.current.has(pageIndex)) {
        return inFlightPromisesRef.current.get(pageIndex);
      }
      requestedPagesRef.current.add(pageIndex);

      const inFlight = inFlightPromisesRef.current;
      const signal = queryAbortRef.current?.signal;
      const promise = (async () => {
        try {
          const useSemanticSearch = Boolean(
            search.trim() || filter.similar_to
          );
          const res = useSemanticSearch
            ? await searchPhotos(baseUrl, {
                q: search,
                offset: pageIndex * PAGE_SIZE,
                limit: PAGE_SIZE,
                sort: "relevance",
                filter,
                signal,
              })
            : await fetchPhotos(baseUrl, {
                grouped, stackId, stacksOnly: stacksOnly && !stackId,
                offset: pageIndex * PAGE_SIZE,
                limit: PAGE_SIZE,
                sort,
                search,
                filter,
                signal,
              });
          if (signal?.aborted || activeKeyRef.current !== expectedKey || inFlight !== inFlightPromisesRef.current) return;
          setTotal(res.total);
          if (!stackId && pageIndex === 0) {
            setCount("stack_count" in res ? res.stack_count : 0);
          }
          res.items.forEach((item, i) => {
            itemsRef.current.set(res.offset + i, item);
          });
          setItemsVersion((v) => v + 1);
        } catch (err) {
          if (signal?.aborted || isAbortError(err)) return;
          if (activeKeyRef.current === expectedKey && inFlight === inFlightPromisesRef.current) {
            setError(err instanceof Error ? err.message : "Could not load photos");
          }
        } finally {
          inFlight.delete(pageIndex);
          if (!signal?.aborted && activeKeyRef.current === expectedKey && inFlight === inFlightPromisesRef.current) {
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
    queryAbortRef.current?.abort();
    const controller = new AbortController();
    queryAbortRef.current = controller;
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
    return () => {
      controller.abort();
      if (queryAbortRef.current === controller) {
        queryAbortRef.current = null;
      }
    };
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

  const selection = usePhotoSelection(queryKey, total, resolveAt, setProblem, actions.busy || saving || comparing);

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
    return <EmptyGallery filter={filter} refined={refined} onClear={onClear} onLibrary={onLibrary} onAdd={onAddFolder}/>;
  }

  return (
    <div className="flex h-full flex-col">
    {confirmCombine && selection.enabled && <Dialog title="Combine into one stack?" busy={saving}
      onClose={() => setConfirmCombine(false)}>
      <p className="text-sm leading-relaxed text-zinc-300">
        This groups the {selection.selected.size} selected items and all photos in their existing stacks.
        You can undo this from the gallery.
      </p>
      <div className="mt-5 flex justify-end gap-2">
        <button className="surface-btn" onClick={() => setConfirmCombine(false)}>Cancel</button>
        <button className="primary-btn" onClick={() => void handleCombineSelected()}>Combine into stack</button>
      </div>
    </Dialog>}
    {comparing && selection.enabled && <ComparePhotos baseUrl={baseUrl} photos={Array.from(selection.selected.values())}
      overrides={actions.favoriteOverrides} onFavorite={actions.onFavorite} busy={actions.busy}
      onClose={() => setComparing(false)}/>}
    {selection.enabled ? <SelectionToolbar actions={actions} selected={selection.selected} total={total}
      pending={selection.pending || saving} covers={grouped && !stack && count > 0}
      onClose={() => { setProblem(""); selection.reset(); }} onAll={selection.all} onCompare={() => setComparing(true)}
      onCombine={grouped && !stack ? () => setConfirmCombine(true) : undefined}/>
      : <GridToolbar controls={controls} total={total} ranked={!!(search || filter.similar_to)}
        insideStack={!!stack} onStart={selection.start} stackCount={count} only={stacksOnly} onOnly={() => setOnly(v => !v)}/>}
    {problem && <div role="alert" className="flex items-center gap-2 px-6 pb-2 text-xs text-rose-300">
      {problem}<button type="button" onClick={() => setProblem("")} title="Dismiss"><X size={14}/></button>
    </div>}
    {grouped && !stack && !selection.enabled && (reviewSuggestions.length > 0 || canUndoStack) &&
      <div className="flex flex-wrap items-center gap-2.5 px-6 pb-2 text-xs text-zinc-400">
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
      </div>}
    {grouped && !stack && !selection.enabled && reviewOpen && reviewSuggestions.length > 0 && (
      <StackReviewPanel
        baseUrl={baseUrl}
        suggestions={reviewSuggestions}
        saving={saving}
        onClose={() => setReviewOpen(false)}
        onResolve={(sugId, action) => void handleResolveSuggestion(sugId, action)}
      />
    )}
    {stack && !selection.enabled && (
      <StackHeaderBar
        stack={stack}
        total={total}
        coverData={coverData}
        compareCoversOpen={compareCoversOpen}
        canUndoStack={canUndoStack}
        saving={saving}
        onBack={back}
        onToggleCompareCovers={() => setCompareCoversOpen((v) => !v)}
        onResetCover={() => void updateStack({ resetCover: true })}
        onUndoStack={() => void handleUndoStack()}
        onSplitStack={() => void handleSplitStack()}
        onToggleExpanded={() => void updateStack({ expanded: !stack.expanded })}
      />
    )}
    {stack && !selection.enabled && compareCoversOpen && coverData && (
      <StackCoverComparePanel
        baseUrl={baseUrl}
        coverData={coverData}
        saving={saving}
        onPinCover={(photoId) => void updateStack({ cover: photoId })}
      />
    )}
    <div ref={observeGrid} className="gallery-scroll min-h-0 flex-1 w-full overflow-y-auto px-6 pb-5 pt-1">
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
                const selected = selection.selected.has(photo.id);
                const favorite = favoriteOf(photo, actions.favoriteOverrides);
                const compactStack = Boolean(stack && tileSize < 205);
                return (
                  <div key={photo.id} className="photo-tile" data-selected={selected} data-selecting={selection.enabled}>
                  <button
                    type="button"
                    aria-pressed={selection.enabled ? selected : undefined}
                    aria-label={photo.file_name}
                    className="tile-photo"
                    onClick={event => {
                      if (selection.enabled || event.ctrlKey || event.metaKey || event.shiftKey) {
                        selection.toggle(photo, itemIdx, event.shiftKey);
                      } else if (isStack && !photo.expanded) {
                        returnTop.current = scrollRef.current?.scrollTop ?? 0;
                        setOpened(photo);
                      } else onSelectPhoto(photo, itemIdx, total, resolveAt);
                    }}
                    style={{ height: `${tileSize}px` }}
                  >
                    <img
                      src={`${baseUrl}${photo.thumbnail_url}`}
                      alt={photo.file_name}
                      loading="lazy"
                      decoding="async"
                      draggable={false}
                      onError={e => { e.currentTarget.hidden = true; }}
                      onLoad={e => { e.currentTarget.hidden = false; }}
                    />
                    <span className="tile-fallback"><ImageOff size={22}/><span>Preview unavailable</span></span>
                    <span className="tile-caption" aria-hidden="true">
                      <span>{photo.file_name}</span>
                      <small>{displayDate(photo.effective_at)}{photo.gps_lat != null && <MapPin size={12}/>}</small>
                    </span>
                  </button>
                  <button type="button" title={selected ? "Deselect photo" : isStack ? "Select cover photo" : "Select photo"}
                    aria-label={`${selected ? "Deselect" : "Select"} ${photo.file_name}`} aria-pressed={selected}
                    className="tile-check tile-action" disabled={selection.pending || actions.busy}
                    onClick={event => selection.toggle(photo, itemIdx, event.shiftKey)}>
                    {selected && <Check size={15} strokeWidth={3}/>}
                  </button>
                  {!selection.enabled && <>
                    <button type="button" className="tile-heart tile-action" aria-pressed={favorite}
                      aria-label={`${favorite ? "Unfavorite" : "Favorite"} ${photo.file_name}`}
                      title={favorite ? "Remove from favorites" : "Add to favorites"} disabled={actions.busy}
                      onClick={() => void actions.onFavorite([photo.id], !favorite)}>
                      <Heart size={16} fill={favorite ? "currentColor" : "none"}/>
                    </button>
                    <button type="button" className="tile-similar tile-action" title="Find similar photos"
                      aria-label={`Find photos similar to ${photo.file_name}`}
                      onClick={() => actions.onSimilar(photo)}><ScanSearch size={16}/></button>
                  </>}
                  {isStack && !selection.enabled && <button type="button"
                    aria-label={photo.expanded ? "Manage separated photos" : "Open stack of " + photo.stack_size + " photos"}
                    onClick={() => {
                      returnTop.current = scrollRef.current?.scrollTop ?? 0;
                      setOpened(photo);
                    }}
                    className="absolute right-2 top-2 flex items-center gap-1.5 rounded-lg bg-black/75 px-2 py-1 text-xs font-semibold text-white ring-1 ring-white/20 hover:bg-indigo-600 cursor-pointer">
                    <Layers size={14}/> {photo.expanded ? "Regroup" : photo.stack_size}
                  </button>}
                  {stack && !selection.enabled && (() => {
                    const cInfo = coverByPhotoId.get(photo.id);
                    const isPinned = cInfo?.is_pinned_cover ?? false;
                    const isRec = cInfo?.is_recommended_cover ?? false;
                    const isCurrentCover = itemIdx === 0;
                    return (
                      <>
                        <div className={`absolute top-2 right-2 flex items-end gap-1 ${compactStack ? "flex-col" : ""}`}>
                          <button
                            type="button"
                            disabled={saving || isPinned || (isCurrentCover && !coverData?.has_manual_override)}
                            onClick={() => void updateStack({cover: photo.id})}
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
                        {cInfo && !compactStack && (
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
