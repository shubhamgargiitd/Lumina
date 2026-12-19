import { useCallback, useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import {
  Album,
  Camera,
  ChevronLeft,
  ChevronRight,
  Eye,
  EyeOff,
  Heart,
  ImageOff,
  Info,
  Layers,
  Loader2,
  MapPin,
  Maximize2,
  RotateCcw,
  ScanSearch,
  Sparkles,
  Trash2,
  User,
  UserCheck,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { fetchPhotoDetail, removePersonFace, setPersonAvatar } from "../api/client";
import type { PhotoDetail, PhotoFilter } from "../api/types";
import {
  clampPan,
  computeDoubleClickTarget,
  computeFittedLayout,
  computeSteppedZoom,
  computeWheelZoom,
  isAtActualSize,
  isAtFit,
  isImagePannable,
  observeStageSize,
  panByOffset,
  resolveImageDimensions,
  resolveLightboxKeyAction,
  zoomAtPoint,
  type Dimensions,
  type Point,
  type ViewportState,
} from "./lightboxViewport";

export interface LightboxModalProps {
  baseUrl: string;
  photoId: number;
  index: number;
  total: number;
  refreshKey?: number;
  onClose: () => void;
  onNavigate: (delta: number) => void;
  onApplyFilter: (filter: PhotoFilter, targetTab?: "photos") => void;
  onPeopleChanged?: () => void;
  favorite?: boolean;
  onToggleFavorite?: (photoId: number) => void;
  favoriteBusy?: boolean;
  onAddToAlbum?: () => void;
  onSimilar?: () => void;
}

interface TooltipButtonProps {
  label: string;
  shortcut?: string;
  title?: string;
  ariaLabel?: string;
  ariaPressed?: boolean;
  ariaBusy?: boolean;
  disabled?: boolean;
  tooltipAlign?: "center" | "end";
  onClick: () => void;
  className: string;
  children: ReactNode;
}

function TooltipButton({
  label,
  shortcut,
  title,
  ariaLabel,
  ariaPressed,
  ariaBusy,
  disabled = false,
  tooltipAlign = "center",
  onClick,
  className,
  children,
}: TooltipButtonProps) {
  const [open, setOpen] = useState(false);

  return (
    <div
      className="relative inline-flex"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
      <button
        type="button"
        title={title}
        aria-label={ariaLabel ?? label}
        aria-pressed={ariaPressed}
        aria-busy={ariaBusy}
        disabled={disabled}
        onClick={() => {
          setOpen(false);
          onClick();
        }}
        onFocus={(e) => {
          try {
            if (e.currentTarget.matches(":focus-visible")) {
              setOpen(true);
            }
          } catch {
            // Ignore selector errors in minimal DOM environments.
          }
        }}
        onBlur={() => setOpen(false)}
        className={className}
      >
        {children}
      </button>
      {open && (
        <div
          role="tooltip"
          className={`pointer-events-none absolute top-full z-40 mt-2 flex items-center gap-1.5 rounded-lg border border-zinc-700/80 bg-zinc-900/95 px-2.5 py-1 text-[11px] font-medium whitespace-nowrap text-zinc-100 shadow-xl backdrop-blur-sm ${
            tooltipAlign === "end" ? "right-0" : "left-1/2 -translate-x-1/2"
          }`}
        >
          <span>{label}</span>
          {shortcut && (
            <kbd className="rounded border border-zinc-700/80 bg-zinc-800 px-1.5 py-0.5 font-mono text-[10px] text-zinc-300">
              {shortcut}
            </kbd>
          )}
        </div>
      )}
    </div>
  );
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function getFocusableElements(container: HTMLElement): HTMLElement[] {
  const selector = [
    "button:not([disabled])",
    "[href]",
    "input:not([disabled])",
    "select:not([disabled])",
    "textarea:not([disabled])",
    '[tabindex]:not([tabindex="-1"])',
  ].join(",");
  return Array.from(container.querySelectorAll<HTMLElement>(selector)).filter(
    (el) => el.getClientRects().length > 0
  );
}

const TOOLBAR_FOCUS_RING =
  "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400/80 focus-visible:ring-offset-1 focus-visible:ring-offset-zinc-950";

export function LightboxModal({
  baseUrl,
  photoId,
  index,
  total,
  refreshKey = 0,
  onClose,
  onNavigate,
  onApplyFilter,
  onPeopleChanged,
  favorite,
  onToggleFavorite,
  favoriteBusy = false,
  onAddToAlbum,
  onSimilar,
}: LightboxModalProps) {
  const [detail, setDetail] = useState<PhotoDetail | null>(null);
  const [showExif, setShowExif] = useState(true);
  const [showFaces, setShowFaces] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [viewport, setViewport] = useState<ViewportState>({ zoom: 1, pan: { x: 0, y: 0 } });
  const [stageSize, setStageSize] = useState<Dimensions>({ width: 0, height: 0 });
  const [naturalSize, setNaturalSize] = useState<Dimensions | null>(null);
  const [imageStatus, setImageStatus] = useState<"loading" | "loaded" | "error">("loading");
  const [isDragging, setIsDragging] = useState(false);
  const [smoothTransition, setSmoothTransition] = useState(false);

  const dialogRef = useRef<HTMLDivElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const activePhotoIdRef = useRef(photoId);
  const dragRef = useRef<{
    pointerId: number;
    startX: number;
    startY: number;
    startPan: Point;
  } | null>(null);

  const detailSize =
    detail?.width && detail?.height ? { width: detail.width, height: detail.height } : null;
  const imageSize = resolveImageDimensions(naturalSize, detailSize);
  const layout = computeFittedLayout(stageSize, imageSize);
  const effectivePan = clampPan(viewport.pan, viewport.zoom, layout, stageSize);
  const pannable = isImagePannable(viewport.zoom, layout, stageSize);
  const atFit = isAtFit({ zoom: viewport.zoom, pan: effectivePan });
  const atActualSize = isAtActualSize(viewport.zoom, layout);

  // Keep latest viewport & layout in refs for non-passive DOM wheel/key listeners.
  const latestRef = useRef({
    viewport,
    effectivePan,
    layout,
    stageSize,
    pannable,
    index,
    total,
    photoId,
    onClose,
    onNavigate,
    onToggleFavorite,
    favoriteBusy,
  });
  latestRef.current = {
    viewport,
    effectivePan,
    layout,
    stageSize,
    pannable,
    index,
    total,
    photoId,
    onClose,
    onNavigate,
    onToggleFavorite,
    favoriteBusy,
  };

  // Focus dialog on mount and restore prior focus on close.
  useEffect(() => {
    const previousFocus =
      typeof document !== "undefined" && document.activeElement instanceof HTMLElement
        ? document.activeElement
        : null;
    dialogRef.current?.focus({ preventScroll: true });
    return () => {
      if (previousFocus && previousFocus.isConnected) {
        previousFocus.focus({ preventScroll: true });
      }
    };
  }, []);

  // Robust reset whenever photoId changes.
  useEffect(() => {
    activePhotoIdRef.current = photoId;
    dragRef.current = null;
    setIsDragging(false);
    setSmoothTransition(false);
    setViewport({ zoom: 1, pan: { x: 0, y: 0 } });
    setNaturalSize(null);
    setImageStatus("loading");
    setDetail(null);
    setError(null);
  }, [photoId]);

  // Fetch metadata for active photo without resetting zoom/pan on refreshKey updates.
  useEffect(() => {
    let cancelled = false;
    setError(null);
    fetchPhotoDetail(baseUrl, photoId)
      .then((res) => {
        if (!cancelled && activePhotoIdRef.current === photoId) {
          setDetail(res);
        }
      })
      .catch((err) => {
        if (!cancelled && activePhotoIdRef.current === photoId) {
          setError(err instanceof Error ? err.message : "Could not load metadata");
        }
      });
    return () => {
      cancelled = true;
    };
  }, [baseUrl, photoId, refreshKey]);

  // Observe stage container dimensions across window resize and drawer toggles.
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    return observeStageSize(el, setStageSize);
  }, []);

  // Keep stored pan aligned with current clamped bounds after resize or drawer toggle.
  useEffect(() => {
    if (effectivePan.x !== viewport.pan.x || effectivePan.y !== viewport.pan.y) {
      setViewport((prev) => {
        const clamped = clampPan(prev.pan, prev.zoom, layout, stageSize);
        if (clamped.x === prev.pan.x && clamped.y === prev.pan.y) return prev;
        return { ...prev, pan: clamped };
      });
    }
  }, [effectivePan.x, effectivePan.y, viewport.pan.x, viewport.pan.y, layout, stageSize]);

  const applyZoom = useCallback((nextZoom: number, focalOffset: Point = { x: 0, y: 0 }, animate = true) => {
    const { viewport: cur, effectivePan: curPan, layout: curLayout, stageSize: curStage } = latestRef.current;
    setSmoothTransition(animate);
    if (Math.abs(nextZoom - 1) <= 0.005) {
      setViewport({ zoom: 1, pan: { x: 0, y: 0 } });
      return;
    }
    setViewport(zoomAtPoint({ zoom: cur.zoom, pan: curPan }, nextZoom, focalOffset, curLayout, curStage));
  }, []);

  const resetToFit = useCallback(() => {
    setSmoothTransition(true);
    setViewport({ zoom: 1, pan: { x: 0, y: 0 } });
  }, []);

  const zoomToActualSize = useCallback(() => {
    const { layout: curLayout } = latestRef.current;
    setSmoothTransition(true);
    setViewport({ zoom: curLayout.actualSizeZoom, pan: { x: 0, y: 0 } });
  }, []);

  // Non-passive wheel listener on stage for cursor-anchored zoom & trackpad pinch support.
  useEffect(() => {
    const stageEl = stageRef.current;
    if (!stageEl) return;

    const handleWheel = (e: WheelEvent) => {
      if (e.deltaY === 0) return;
      e.preventDefault();
      const { viewport: cur, effectivePan: curPan, layout: curLayout, stageSize: curStage } =
        latestRef.current;
      const rect = stageEl.getBoundingClientRect();
      const pointerOffset: Point = {
        x: e.clientX - (rect.left + rect.width / 2),
        y: e.clientY - (rect.top + rect.height / 2),
      };
      const nextZoom = computeWheelZoom(cur.zoom, e.deltaY, e.deltaMode, rect.height, curLayout);
      setSmoothTransition(false);
      if (nextZoom === 1) {
        setViewport({ zoom: 1, pan: { x: 0, y: 0 } });
      } else {
        setViewport(zoomAtPoint({ zoom: cur.zoom, pan: curPan }, nextZoom, pointerOffset, curLayout, curStage));
      }
    };

    stageEl.addEventListener("wheel", handleWheel, { passive: false });
    return () => stageEl.removeEventListener("wheel", handleWheel);
  }, []);

  // Keyboard navigation, zoom, pan, inspector, faces, favorite, and modal focus trap.
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (document.querySelector("dialog[open]")) return;
      if (e.key === "Tab" && dialogRef.current) {
        const focusable = getFocusableElements(dialogRef.current);
        if (focusable.length === 0) {
          e.preventDefault();
          dialogRef.current.focus({ preventScroll: true });
          return;
        }
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        const active = document.activeElement;
        if (e.shiftKey) {
          if (active === first || active === dialogRef.current || !dialogRef.current.contains(active)) {
            e.preventDefault();
            last.focus({ preventScroll: true });
          }
        } else if (active === last || !dialogRef.current.contains(active)) {
          e.preventDefault();
          first.focus({ preventScroll: true });
        }
        return;
      }

      const cur = latestRef.current;
      const action = resolveLightboxKeyAction(e, {
        index: cur.index,
        total: cur.total,
        hasFavoriteHandler: Boolean(cur.onToggleFavorite),
        favoriteBusy: cur.favoriteBusy,
        isPannable: cur.pannable,
      });
      if (!action) return;
      if (action.preventDefault) e.preventDefault();

      switch (action.type) {
        case "close":
          cur.onClose();
          break;
        case "navigate":
          cur.onNavigate(action.delta);
          break;
        case "zoom-in":
          applyZoom(computeSteppedZoom(cur.viewport.zoom, 1, cur.layout));
          break;
        case "zoom-out":
          applyZoom(computeSteppedZoom(cur.viewport.zoom, -1, cur.layout));
          break;
        case "zoom-fit":
          resetToFit();
          break;
        case "zoom-actual":
          zoomToActualSize();
          break;
        case "pan":
          setSmoothTransition(true);
          setViewport(
            panByOffset(
              { zoom: cur.viewport.zoom, pan: cur.effectivePan },
              action.dx,
              action.dy,
              cur.layout,
              cur.stageSize
            )
          );
          break;
        case "toggle-exif":
          setShowExif((v) => !v);
          break;
        case "toggle-faces":
          setShowFaces((v) => !v);
          break;
        case "toggle-favorite":
          cur.onToggleFavorite?.(cur.photoId);
          break;
        case "noop":
          break;
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [applyZoom, resetToFit, zoomToActualSize]);

  const handleStageDoubleClick = (e: React.MouseEvent<HTMLDivElement>) => {
    const target = e.target as HTMLElement | null;
    if (target?.closest('[data-no-stage-gesture="true"], button, a')) return;
    const rect = stageRef.current?.getBoundingClientRect();
    const pointerOffset: Point = rect
      ? {
          x: e.clientX - (rect.left + rect.width / 2),
          y: e.clientY - (rect.top + rect.height / 2),
        }
      : { x: 0, y: 0 };
    const nextZoom = computeDoubleClickTarget({ zoom: viewport.zoom, pan: effectivePan }, layout);
    applyZoom(nextZoom, nextZoom === 1 ? { x: 0, y: 0 } : pointerOffset, true);
  };

  const handleStagePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 || !pannable) return;
    const target = e.target as HTMLElement | null;
    if (target?.closest('[data-no-stage-gesture="true"], button, a')) return;
    e.preventDefault();
    e.currentTarget.setPointerCapture?.(e.pointerId);
    dragRef.current = {
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      startPan: effectivePan,
    };
    setSmoothTransition(false);
    setIsDragging(true);
  };

  const handleStagePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;
    const dx = e.clientX - drag.startX;
    const dy = e.clientY - drag.startY;
    setViewport((prev) => ({
      zoom: prev.zoom,
      pan: clampPan({ x: drag.startPan.x + dx, y: drag.startPan.y + dy }, prev.zoom, layout, stageSize),
    }));
  };

  const endDrag = (e: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;
    dragRef.current = null;
    setIsDragging(false);
    if (e.currentTarget.hasPointerCapture?.(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  const hasExplicitFrame = layout.width > 0 && layout.height > 0;
  const counterLabel = total > 0 ? `${Math.min(index + 1, total)} / ${total}` : "0 / 0";
  const faceLabelCounterScale = Math.max(0.35, Math.min(1, 1 / viewport.zoom));

  return (
    <div
      ref={dialogRef}
      role="dialog"
      aria-modal="true"
      aria-label={detail?.file_name ? `Photo viewer: ${detail.file_name}` : "Photo viewer"}
      tabIndex={-1}
      className="fixed inset-0 z-50 flex bg-zinc-950/95 text-zinc-100 backdrop-blur-md outline-none"
    >
      {/* Main image stage */}
      <div className="relative flex min-w-0 flex-1 flex-col overflow-hidden">
        {/* Compact top control bar */}
        <header className="viewer-heading z-20 flex h-13 shrink-0 items-center justify-between gap-3 border-b border-zinc-800/70 bg-zinc-950/75 px-4 text-xs text-zinc-300 backdrop-blur-md">
          <div className="flex min-w-0 items-center gap-2.5">
            <span className="truncate font-medium text-zinc-100">
              {detail?.file_name ?? (error ? "Photo" : "Loading...")}
            </span>
            <span className="shrink-0 rounded-md bg-zinc-900/90 px-2 py-0.5 text-[11px] font-medium tabular-nums text-zinc-400 ring-1 ring-zinc-800">
              {counterLabel}
            </span>
            {detail?.width && detail?.height && (
              <span className="hidden shrink-0 text-[11px] tabular-nums text-zinc-500 xl:inline">
                {detail.width} × {detail.height}
              </span>
            )}
          </div>

          <div className="flex shrink-0 items-center gap-1.5">
            {/* Zoom & Fit/1:1 controls */}
            <div className="flex items-center gap-0.5 rounded-xl border border-zinc-800/80 bg-zinc-900/90 p-1 shadow-sm">
              <TooltipButton
                label="Zoom out"
                shortcut="-"
                title="Zoom out"
                disabled={viewport.zoom <= layout.minZoom}
                onClick={() => applyZoom(computeSteppedZoom(viewport.zoom, -1, layout))}
                className={`rounded-lg p-1.5 text-zinc-300 transition hover:bg-zinc-800 hover:text-white disabled:opacity-35 disabled:pointer-events-none cursor-pointer ${TOOLBAR_FOCUS_RING}`}
              >
                <ZoomOut className="h-3.5 w-3.5" />
              </TooltipButton>

              <span
                aria-live="polite"
                className="min-w-[3.1rem] text-center text-[11px] font-medium tabular-nums text-zinc-200 select-none"
              >
                {Math.round(viewport.zoom * 100)}%
              </span>

              <TooltipButton
                label="Zoom in"
                shortcut="+"
                title="Zoom in"
                disabled={viewport.zoom >= layout.maxZoom}
                onClick={() => applyZoom(computeSteppedZoom(viewport.zoom, 1, layout))}
                className={`rounded-lg p-1.5 text-zinc-300 transition hover:bg-zinc-800 hover:text-white disabled:opacity-35 disabled:pointer-events-none cursor-pointer ${TOOLBAR_FOCUS_RING}`}
              >
                <ZoomIn className="h-3.5 w-3.5" />
              </TooltipButton>

              <div className="mx-0.5 h-3.5 w-px bg-zinc-800" aria-hidden="true" />

              <TooltipButton
                label="Fit to screen"
                shortcut="0"
                ariaPressed={atFit}
                onClick={resetToFit}
                className={`inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] font-medium transition cursor-pointer ${TOOLBAR_FOCUS_RING} ${
                  atFit
                    ? "bg-indigo-500/20 text-indigo-300 ring-1 ring-indigo-500/40"
                    : "text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100"
                }`}
              >
                <Maximize2 className="h-3 w-3" />
                <span>Fit</span>
              </TooltipButton>

              <TooltipButton
                label="Actual size (1:1)"
                shortcut="1"
                ariaPressed={atActualSize && !atFit}
                onClick={zoomToActualSize}
                className={`rounded-lg px-2 py-1 text-[11px] font-medium tabular-nums transition cursor-pointer ${TOOLBAR_FOCUS_RING} ${
                  atActualSize && !atFit
                    ? "bg-violet-500/20 text-violet-300 ring-1 ring-violet-500/40"
                    : "text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100"
                }`}
              >
                1:1
              </TooltipButton>

              {!atFit && (
                <TooltipButton
                  label="Reset zoom"
                  shortcut="0"
                  title="Reset zoom"
                  onClick={resetToFit}
                  className={`rounded-lg p-1.5 text-zinc-400 transition hover:bg-zinc-800 hover:text-zinc-100 cursor-pointer ${TOOLBAR_FOCUS_RING}`}
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                </TooltipButton>
              )}
            </div>

            {/* Favorite action (parent owns persistence) */}
            {onToggleFavorite && (
              <TooltipButton
                label={favoriteBusy ? "Updating favorite..." : favorite ? "Unfavorite" : "Favorite"}
                shortcut="F"
                ariaLabel={favorite ? "Remove from favorites" : "Add to favorites"}
                ariaPressed={Boolean(favorite)}
                ariaBusy={favoriteBusy || undefined}
                disabled={favoriteBusy}
                onClick={() => onToggleFavorite(photoId)}
                className={`inline-flex items-center gap-1.5 rounded-xl border px-2.5 py-1.5 text-xs font-medium transition cursor-pointer disabled:opacity-60 disabled:cursor-wait ${TOOLBAR_FOCUS_RING} ${
                  favorite
                    ? "border-rose-500/40 bg-rose-500/15 text-rose-300 hover:bg-rose-500/25"
                    : "border-zinc-800/80 bg-zinc-900/90 text-zinc-300 hover:bg-zinc-800 hover:text-white"
                }`}
              >
                {favoriteBusy ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Heart className={`h-3.5 w-3.5 ${favorite ? "fill-current" : ""}`} />
                )}
              </TooltipButton>
            )}

            {/* Face overlay toggle */}
            {detail && detail.faces.length > 0 && (
              <TooltipButton
                label={showFaces ? "Hide face boxes" : "Show face boxes"}
                shortcut={onToggleFavorite ? "Shift+F" : "F"}
                ariaPressed={showFaces}
                onClick={() => setShowFaces((v) => !v)}
                className={`inline-flex items-center gap-1.5 rounded-xl border px-2.5 py-1.5 text-xs font-medium transition cursor-pointer ${TOOLBAR_FOCUS_RING} ${
                  showFaces
                    ? "border-indigo-500/40 bg-indigo-500/20 text-indigo-300 hover:bg-indigo-500/30"
                    : "border-zinc-800/80 bg-zinc-900/90 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
                }`}
              >
                {showFaces ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
                <span className="hidden lg:inline">Faces ({detail.faces.length})</span>
              </TooltipButton>
            )}

            {/* EXIF drawer toggle */}
            <TooltipButton
              label={showExif ? "Hide inspector" : "Show inspector"}
              shortcut="I"
              ariaPressed={showExif}
              tooltipAlign="end"
              onClick={() => setShowExif((v) => !v)}
              className={`inline-flex items-center gap-1.5 rounded-xl border px-2.5 py-1.5 text-xs font-medium transition cursor-pointer ${TOOLBAR_FOCUS_RING} ${
                showExif
                  ? "border-violet-500/40 bg-violet-500/15 text-violet-200 hover:bg-violet-500/25"
                  : "border-zinc-800/80 bg-zinc-900/90 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200"
              }`}
            >
              <Info className="h-3.5 w-3.5" />
              <span className="hidden lg:inline">EXIF</span>
            </TooltipButton>

            {/* Close button */}
            <TooltipButton
              label="Close"
              shortcut="Esc"
              ariaLabel="Close lightbox"
              tooltipAlign="end"
              onClick={onClose}
              className={`rounded-xl border border-zinc-800/80 bg-zinc-900/90 p-1.5 text-zinc-300 transition hover:bg-zinc-800 hover:text-white cursor-pointer ${TOOLBAR_FOCUS_RING}`}
            >
              <X className="h-4 w-4" />
            </TooltipButton>
          </div>
        </header>

        {error && (
          <div
            role="alert"
            className="z-20 mx-4 mt-2 rounded-lg border border-rose-500/30 bg-rose-950/60 px-3 py-1.5 text-xs text-rose-200"
          >
            {error}
          </div>
        )}

        {/* Full-resolution image stage */}
        <div className="relative flex min-h-0 flex-1 overflow-hidden p-4 sm:p-6">
          <div
            ref={stageRef}
            onDoubleClick={handleStageDoubleClick}
            onPointerDown={handleStagePointerDown}
            onPointerMove={handleStagePointerMove}
            onPointerUp={endDrag}
            onPointerCancel={endDrag}
            style={{ touchAction: "none" }}
            className={`relative flex h-full w-full items-center justify-center select-none ${
              pannable ? (isDragging ? "cursor-grabbing" : "cursor-grab") : "cursor-default"
            }`}
          >
            {index > 0 && (
              <button
                type="button"
                data-no-stage-gesture="true"
                onClick={() => onNavigate(-1)}
                title="Previous photo (←)"
                aria-label="Previous photo"
                className={`absolute left-1 sm:left-2 z-20 rounded-full border border-zinc-700/70 bg-zinc-900/80 p-2.5 text-zinc-200 shadow-lg backdrop-blur-sm transition hover:border-indigo-400/50 hover:bg-zinc-800 hover:text-white cursor-pointer ${TOOLBAR_FOCUS_RING}`}
              >
                <ChevronLeft className="h-5 w-5" />
              </button>
            )}

            {imageStatus === "error" ? (
              <div className="flex flex-col items-center gap-2 rounded-2xl border border-zinc-800 bg-zinc-900/70 px-6 py-8 text-center">
                <ImageOff className="h-8 w-8 text-zinc-500" />
                <p className="text-sm font-medium text-zinc-200">Unable to display image</p>
                <p className="text-xs text-zinc-500">
                  The full-resolution file could not be loaded.
                </p>
              </div>
            ) : (
              <div
                style={{
                  width: hasExplicitFrame ? `${layout.width}px` : undefined,
                  height: hasExplicitFrame ? `${layout.height}px` : undefined,
                  transform: `translate3d(${effectivePan.x}px, ${effectivePan.y}px, 0) scale(${viewport.zoom})`,
                  transformOrigin: "center center",
                }}
                className={`relative flex items-center justify-center ${
                  smoothTransition ? "transition-transform duration-150 ease-out" : "transition-none"
                } ${hasExplicitFrame ? "" : "max-h-full max-w-full"}`}
              >
                <img
                  key={photoId}
                  src={`${baseUrl}/api/media/full/${photoId}`}
                  alt={detail?.file_name ?? "Photo"}
                  draggable={false}
                  onLoad={(e) => {
                    if (activePhotoIdRef.current !== photoId) return;
                    const img = e.currentTarget;
                    setImageStatus("loaded");
                    if (img.naturalWidth > 0 && img.naturalHeight > 0) {
                      setNaturalSize({ width: img.naturalWidth, height: img.naturalHeight });
                    }
                  }}
                  onError={() => {
                    if (activePhotoIdRef.current !== photoId) return;
                    setImageStatus("error");
                  }}
                  className={`block rounded-xl shadow-2xl shadow-black/70 select-none ${
                    hasExplicitFrame
                      ? "h-full w-full object-contain"
                      : "max-h-full max-w-full object-contain"
                  }`}
                />

                {showFaces &&
                  detail?.faces.map((face) => {
                    const x1 = Math.max(0, Math.min(1, face.bbox_x1));
                    const y1 = Math.max(0, Math.min(1, face.bbox_y1));
                    const x2 = Math.max(x1, Math.min(1, face.bbox_x2));
                    const y2 = Math.max(y1, Math.min(1, face.bbox_y2));
                    const placeLabelAbove = y2 > 0.86;

                    return (
                      <div
                        key={face.id}
                        style={{
                          left: `${x1 * 100}%`,
                          top: `${y1 * 100}%`,
                          width: `${(x2 - x1) * 100}%`,
                          height: `${(y2 - y1) * 100}%`,
                        }}
                        className="absolute rounded-md border-2 border-indigo-400/90 shadow-[0_0_0_1px_rgba(9,9,11,0.75)]"
                      >
                        {(face.person_name || face.person_cluster_id != null) && (
                          <div
                            data-no-stage-gesture="true"
                            style={{
                              transform: `scale(${faceLabelCounterScale})`,
                              transformOrigin: placeLabelAbove ? "bottom left" : "top left",
                            }}
                            className={`absolute left-0 flex items-center gap-1 rounded-md border border-indigo-400/40 bg-zinc-950/90 px-1.5 py-0.5 text-[10px] font-medium whitespace-nowrap text-zinc-100 shadow-lg backdrop-blur-sm ${
                              placeLabelAbove ? "bottom-full mb-1" : "top-full mt-1"
                            }`}
                          >
                            <span className="text-indigo-200">
                              {face.person_name ?? `Person #${face.person_cluster_id}`}
                            </span>
                            {face.person_cluster_id != null && (
                              <>
                                <button
                                  type="button"
                                  data-no-stage-gesture="true"
                                  title="Set as person avatar"
                                  aria-label="Set as person avatar"
                                  onPointerDown={(e) => e.stopPropagation()}
                                  onDoubleClick={(e) => e.stopPropagation()}
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    const targetPhotoId = photoId;
                                    void setPersonAvatar(baseUrl, face.person_cluster_id!, face.id)
                                      .then(() => {
                                        if (activePhotoIdRef.current === targetPhotoId) {
                                          onPeopleChanged?.();
                                        }
                                      })
                                      .catch((err) => {
                                        if (activePhotoIdRef.current === targetPhotoId) {
                                          setError(
                                            err instanceof Error ? err.message : "Face update failed"
                                          );
                                        }
                                      });
                                  }}
                                  className={`rounded p-0.5 text-indigo-300 transition hover:bg-indigo-500/30 hover:text-white cursor-pointer ${TOOLBAR_FOCUS_RING}`}
                                >
                                  <UserCheck className="h-2.5 w-2.5" />
                                </button>
                                <button
                                  type="button"
                                  data-no-stage-gesture="true"
                                  title="Remove misclassified face"
                                  aria-label="Remove misclassified face"
                                  onPointerDown={(e) => e.stopPropagation()}
                                  onDoubleClick={(e) => e.stopPropagation()}
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    const targetPhotoId = photoId;
                                    void removePersonFace(baseUrl, face.person_cluster_id!, face.id)
                                      .then(() => {
                                        if (activePhotoIdRef.current !== targetPhotoId) return;
                                        setDetail((prev) =>
                                          prev
                                            ? {
                                                ...prev,
                                                faces: prev.faces.map((f) =>
                                                  f.id === face.id
                                                    ? { ...f, person_cluster_id: null, person_name: null }
                                                    : f
                                                ),
                                              }
                                            : prev
                                        );
                                        onPeopleChanged?.();
                                      })
                                      .catch((err) => {
                                        if (activePhotoIdRef.current === targetPhotoId) {
                                          setError(
                                            err instanceof Error ? err.message : "Face update failed"
                                          );
                                        }
                                      });
                                  }}
                                  className={`rounded p-0.5 text-rose-300 transition hover:bg-rose-500/30 hover:text-white cursor-pointer ${TOOLBAR_FOCUS_RING}`}
                                >
                                  <Trash2 className="h-2.5 w-2.5" />
                                </button>
                              </>
                            )}
                          </div>
                        )}
                      </div>
                    );
                  })}
              </div>
            )}

            {index < total - 1 && (
              <button
                type="button"
                data-no-stage-gesture="true"
                onClick={() => onNavigate(1)}
                title="Next photo (→)"
                aria-label="Next photo"
                className={`absolute right-1 sm:right-2 z-20 rounded-full border border-zinc-700/70 bg-zinc-900/80 p-2.5 text-zinc-200 shadow-lg backdrop-blur-sm transition hover:border-indigo-400/50 hover:bg-zinc-800 hover:text-white cursor-pointer ${TOOLBAR_FOCUS_RING}`}
              >
                <ChevronRight className="h-5 w-5" />
              </button>
            )}

            {/* Subtle viewport status pill when zoomed/panned */}
            {!atFit && imageStatus !== "error" && (
              <div className="pointer-events-none absolute bottom-1 left-1/2 z-20 -translate-x-1/2 rounded-full border border-zinc-800/90 bg-zinc-900/85 px-3 py-1 text-[11px] text-zinc-300 shadow-lg backdrop-blur-sm">
                <span className="tabular-nums font-medium text-indigo-300">
                  {Math.round(viewport.zoom * 100)}%
                </span>
                <span className="mx-1.5 text-zinc-600">·</span>
                <span>{pannable ? "Drag to pan · 0 to fit" : "Double-click or 0 to fit"}</span>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* EXIF & Clustering Inspector Drawer */}
      {showExif && (
        <aside className="flex w-72 shrink-0 flex-col overflow-y-auto border-l border-zinc-800/80 bg-zinc-950/95 p-4 text-xs lg:w-80 lg:p-5">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold tracking-tight text-zinc-100">Details & EXIF</h3>
            <span className="rounded-md bg-zinc-900 px-1.5 py-0.5 font-mono text-[10px] text-zinc-500 ring-1 ring-zinc-800">
              I
            </span>
          </div>

          {!detail ? (
            <p className="mt-4 text-zinc-500">{error ?? "Loading metadata..."}</p>
          ) : (
            <div className="mt-4 space-y-4">
              <div className="flex flex-wrap gap-2">
                {onAddToAlbum && <button className="surface-btn h-8 flex-1 px-2 text-xs" onClick={onAddToAlbum}>
                  <Album size={14}/>Add to album
                </button>}
                {onSimilar && <button className="surface-btn h-8 flex-1 px-2 text-xs" onClick={onSimilar}>
                  <ScanSearch size={14}/>Find similar
                </button>}
              </div>
              <section className="rounded-xl border border-zinc-800/70 bg-zinc-900/40 p-3">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
                  File
                </div>
                <dl className="mt-2 space-y-1.5 text-zinc-300">
                  <div className="flex justify-between gap-2">
                    <dt className="text-zinc-500">Name</dt>
                    <dd className="truncate font-medium text-right text-zinc-100">
                      {detail.file_name}
                    </dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-zinc-500">Dimensions</dt>
                    <dd className="tabular-nums">
                      {detail.width && detail.height ? `${detail.width} × ${detail.height}` : "—"}
                    </dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-zinc-500">Size</dt>
                    <dd className="tabular-nums">{formatBytes(detail.file_size)}</dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-zinc-500">Date</dt>
                    <dd className="text-right">
                      {new Date(detail.taken_at || detail.effective_at).toLocaleString()}
                    </dd>
                  </div>
                </dl>
              </section>

              {(detail.camera_make || detail.camera_model || Object.keys(detail.exif).length > 0) && (
                <section className="rounded-xl border border-zinc-800/70 bg-zinc-900/40 p-3">
                  <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
                    <Camera className="h-3.5 w-3.5 text-indigo-400/80" />
                    Camera & Exposure
                  </div>
                  <dl className="mt-2 space-y-1.5 text-zinc-300">
                    {(detail.camera_make || detail.camera_model) && (
                      <div className="flex justify-between gap-2">
                        <dt className="text-zinc-500">Body</dt>
                        <dd className="truncate text-right">
                          {[detail.camera_make, detail.camera_model].filter(Boolean).join(" ")}
                        </dd>
                      </div>
                    )}
                    {detail.lens_model && (
                      <div className="flex justify-between gap-2">
                        <dt className="text-zinc-500">Lens</dt>
                        <dd className="truncate text-right">{detail.lens_model}</dd>
                      </div>
                    )}
                    {detail.exif.focal_length_mm !== undefined && (
                      <div className="flex justify-between gap-2">
                        <dt className="text-zinc-500">Focal Length</dt>
                        <dd className="tabular-nums">{String(detail.exif.focal_length_mm)} mm</dd>
                      </div>
                    )}
                    {detail.exif.aperture !== undefined && (
                      <div className="flex justify-between gap-2">
                        <dt className="text-zinc-500">Aperture</dt>
                        <dd className="tabular-nums">f/{String(detail.exif.aperture)}</dd>
                      </div>
                    )}
                    {detail.exif.exposure_time !== undefined && (
                      <div className="flex justify-between gap-2">
                        <dt className="text-zinc-500">Shutter</dt>
                        <dd className="tabular-nums">{String(detail.exif.exposure_time)}</dd>
                      </div>
                    )}
                    {detail.exif.iso !== undefined && (
                      <div className="flex justify-between gap-2">
                        <dt className="text-zinc-500">ISO</dt>
                        <dd className="tabular-nums">{String(detail.exif.iso)}</dd>
                      </div>
                    )}
                  </dl>
                </section>
              )}

              {(detail.gps_lat != null || detail.trip_name) && (
                <section className="rounded-xl border border-zinc-800/70 bg-zinc-900/40 p-3">
                  <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
                    <MapPin className="h-3.5 w-3.5 text-indigo-400/80" />
                    Location & Trip
                  </div>
                  <div className="mt-2 space-y-2">
                    {detail.trip_cluster_id && detail.trip_name && (
                      <button
                        type="button"
                        onClick={() => {
                          onApplyFilter(
                            { trip_id: detail.trip_cluster_id!, label: detail.trip_name! },
                            "photos"
                          );
                          onClose();
                        }}
                        className={`inline-flex items-center gap-1.5 rounded-lg bg-indigo-500/15 px-2.5 py-1 text-xs font-medium text-indigo-300 ring-1 ring-indigo-500/30 transition hover:bg-indigo-500/25 cursor-pointer ${TOOLBAR_FOCUS_RING}`}
                      >
                        <MapPin className="h-3 w-3" />
                        {detail.trip_name}
                      </button>
                    )}
                    {detail.gps_lat != null && detail.gps_lon != null && (
                      <p className="text-[11px] text-zinc-500 tabular-nums">
                        {detail.gps_lat.toFixed(5)}, {detail.gps_lon.toFixed(5)}
                      </p>
                    )}
                  </div>
                </section>
              )}

              {detail.faces.length > 0 && (
                <section className="rounded-xl border border-zinc-800/70 bg-zinc-900/40 p-3">
                  <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
                    <User className="h-3.5 w-3.5 text-indigo-400/80" />
                    People
                  </div>
                  <div className="mt-2 flex flex-wrap gap-1.5">
                    {detail.faces.map((f) =>
                      f.person_cluster_id && f.person_name ? (
                        <button
                          key={f.id}
                          type="button"
                          onClick={() => {
                            onApplyFilter(
                              { person_id: f.person_cluster_id!, label: f.person_name! },
                              "photos"
                            );
                            onClose();
                          }}
                          className={`rounded-full bg-indigo-500/15 px-2.5 py-1 text-[11px] font-medium text-indigo-300 ring-1 ring-indigo-500/30 transition hover:bg-indigo-500/25 cursor-pointer ${TOOLBAR_FOCUS_RING}`}
                        >
                          {f.person_name}
                        </button>
                      ) : (
                        <span
                          key={f.id}
                          className="rounded-full bg-zinc-900 px-2.5 py-1 text-[11px] text-zinc-500 ring-1 ring-zinc-800"
                        >
                          Unassigned face
                        </span>
                      )
                    )}
                  </div>
                </section>
              )}

              {(detail.categories.length > 0 || detail.scene_theme_label) && (
                <section className="rounded-xl border border-zinc-800/70 bg-zinc-900/40 p-3">
                  <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
                    <Layers className="h-3.5 w-3.5 text-violet-400/80" />
                    Scenes & Themes
                  </div>
                  <div className="mt-2 space-y-2">
                    {detail.categories.map((cat) => (
                      <button
                        key={cat.category_name}
                        type="button"
                        onClick={() => {
                          onApplyFilter(
                            { category: cat.category_name, label: cat.category_name },
                            "photos"
                          );
                          onClose();
                        }}
                        className={`flex w-full items-center justify-between rounded-lg bg-zinc-900/90 px-2.5 py-1.5 text-left ring-1 ring-zinc-800/80 transition hover:bg-zinc-800 cursor-pointer ${TOOLBAR_FOCUS_RING}`}
                      >
                        <span className="truncate text-zinc-200">{cat.category_name}</span>
                        <span className="text-[11px] text-zinc-500 tabular-nums">
                          {Math.round(cat.score * 100)}%
                        </span>
                      </button>
                    ))}
                    {detail.scene_cluster_id && detail.scene_theme_label && (
                      <button
                        type="button"
                        onClick={() => {
                          onApplyFilter(
                            {
                              scene_cluster_id: detail.scene_cluster_id!,
                              label: detail.scene_theme_label!,
                            },
                            "photos"
                          );
                          onClose();
                        }}
                        className={`inline-flex items-center gap-1.5 rounded-lg bg-violet-500/15 px-2.5 py-1 text-[11px] font-medium text-violet-300 ring-1 ring-violet-500/30 transition hover:bg-violet-500/25 cursor-pointer ${TOOLBAR_FOCUS_RING}`}
                      >
                        <Sparkles className="h-3 w-3" />
                        {detail.scene_theme_label}
                      </button>
                    )}
                  </div>
                </section>
              )}

              <section className="rounded-xl border border-zinc-800/70 bg-zinc-900/40 p-3">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
                  Source Path
                </div>
                <p className="mt-1 break-all text-[11px] text-zinc-500">
                  {detail.file_path}
                </p>
              </section>
            </div>
          )}
        </aside>
      )}
    </div>
  );
}
