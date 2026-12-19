export interface Dimensions {
  width: number;
  height: number;
}

export interface Point {
  x: number;
  y: number;
}

export interface FittedLayout {
  width: number;
  height: number;
  fitScale: number;
  actualSizeZoom: number;
  minZoom: number;
  maxZoom: number;
}

export interface ViewportState {
  zoom: number;
  pan: Point;
}

export interface KeyEventLike {
  key: string;
  code?: string;
  shiftKey?: boolean;
  ctrlKey?: boolean;
  metaKey?: boolean;
  altKey?: boolean;
  defaultPrevented?: boolean;
  target?: unknown;
}

export interface KeyContext {
  index: number;
  total: number;
  hasFavoriteHandler: boolean;
  favoriteBusy: boolean;
  isPannable: boolean;
}

export type LightboxKeyAction =
  | { type: "close"; preventDefault: boolean }
  | { type: "navigate"; delta: number; preventDefault: boolean }
  | { type: "zoom-in"; preventDefault: boolean }
  | { type: "zoom-out"; preventDefault: boolean }
  | { type: "zoom-fit"; preventDefault: boolean }
  | { type: "zoom-actual"; preventDefault: boolean }
  | { type: "pan"; dx: number; dy: number; preventDefault: boolean }
  | { type: "toggle-exif"; preventDefault: boolean }
  | { type: "toggle-faces"; preventDefault: boolean }
  | { type: "toggle-favorite"; preventDefault: boolean }
  | { type: "noop"; preventDefault: boolean };

export const MIN_ZOOM = 0.5;
export const DEFAULT_MAX_ZOOM = 4;
export const ABSOLUTE_MAX_ZOOM = 20;
export const KEYBOARD_PAN_STEP = 80;

function normalizeZero(value: number): number {
  return Object.is(value, -0) || value === 0 ? 0 : value;
}

export function resolveImageDimensions(
  natural: Dimensions | null,
  detail: Dimensions | null
): Dimensions | null {
  if (natural && natural.width > 0 && natural.height > 0) {
    // Preserve metadata dimensions when an environment substitutes a 1x1 placeholder image.
    if (
      natural.width <= 1 &&
      natural.height <= 1 &&
      detail &&
      detail.width > 1 &&
      detail.height > 1
    ) {
      return detail;
    }
    return natural;
  }
  if (detail && detail.width > 0 && detail.height > 0) {
    return detail;
  }
  return null;
}

export function computeFittedLayout(
  stage: Dimensions,
  image: Dimensions | null
): FittedLayout {
  if (
    !image ||
    image.width <= 0 ||
    image.height <= 0 ||
    stage.width <= 0 ||
    stage.height <= 0
  ) {
    return {
      width: 0,
      height: 0,
      fitScale: 1,
      actualSizeZoom: 1,
      minZoom: MIN_ZOOM,
      maxZoom: DEFAULT_MAX_ZOOM,
    };
  }

  const fitScale = Math.max(
    0.01,
    Math.min(1, stage.width / image.width, stage.height / image.height)
  );
  const width = image.width * fitScale;
  const height = image.height * fitScale;
  const actualSizeZoom = Math.max(1, 1 / fitScale);
  const maxZoom = Math.min(
    ABSOLUTE_MAX_ZOOM,
    Math.max(DEFAULT_MAX_ZOOM, Number((actualSizeZoom * 2).toFixed(2)))
  );

  return {
    width,
    height,
    fitScale,
    actualSizeZoom,
    minZoom: MIN_ZOOM,
    maxZoom,
  };
}

export function clampZoom(
  zoom: number,
  minZoom = MIN_ZOOM,
  maxZoom = DEFAULT_MAX_ZOOM
): number {
  if (!Number.isFinite(zoom)) return 1;
  return Math.min(maxZoom, Math.max(minZoom, zoom));
}

export function clampPan(
  pan: Point,
  zoom: number,
  base: Dimensions,
  stage: Dimensions
): Point {
  if (
    base.width <= 0 ||
    base.height <= 0 ||
    stage.width <= 0 ||
    stage.height <= 0 ||
    !Number.isFinite(zoom)
  ) {
    return { x: 0, y: 0 };
  }
  const maxX = Math.max(0, (base.width * zoom - stage.width) / 2);
  const maxY = Math.max(0, (base.height * zoom - stage.height) / 2);
  const x = Number.isFinite(pan.x) ? Math.min(maxX, Math.max(-maxX, pan.x)) : 0;
  const y = Number.isFinite(pan.y) ? Math.min(maxY, Math.max(-maxY, pan.y)) : 0;
  return { x: normalizeZero(x), y: normalizeZero(y) };
}

export function isImagePannable(
  zoom: number,
  base: Dimensions,
  stage: Dimensions
): boolean {
  if (base.width <= 0 || base.height <= 0 || stage.width <= 0 || stage.height <= 0) {
    return false;
  }
  return base.width * zoom > stage.width + 0.5 || base.height * zoom > stage.height + 0.5;
}

export function isAtFit(state: ViewportState): boolean {
  return (
    Math.abs(state.zoom - 1) <= 0.01 &&
    Math.abs(state.pan.x) <= 0.5 &&
    Math.abs(state.pan.y) <= 0.5
  );
}

export function isAtActualSize(zoom: number, layout: FittedLayout): boolean {
  return Math.abs(zoom - layout.actualSizeZoom) <= Math.max(0.02, layout.actualSizeZoom * 0.015);
}

export function zoomAtPoint(
  state: ViewportState,
  targetZoom: number,
  pointerOffsetFromCenter: Point,
  layout: FittedLayout,
  stage: Dimensions
): ViewportState {
  const prevZoom = Math.max(0.01, Number.isFinite(state.zoom) ? state.zoom : 1);
  const nextZoom = clampZoom(targetZoom, layout.minZoom, layout.maxZoom);

  if (layout.width <= 0 || layout.height <= 0) {
    return { zoom: nextZoom, pan: { x: 0, y: 0 } };
  }

  const ratio = nextZoom / prevZoom;
  const rawPan = {
    x: pointerOffsetFromCenter.x - (pointerOffsetFromCenter.x - state.pan.x) * ratio,
    y: pointerOffsetFromCenter.y - (pointerOffsetFromCenter.y - state.pan.y) * ratio,
  };
  return {
    zoom: nextZoom,
    pan: clampPan(rawPan, nextZoom, layout, stage),
  };
}

export function computeSteppedZoom(
  currentZoom: number,
  direction: 1 | -1,
  layout: FittedLayout
): number {
  const safeZoom = clampZoom(currentZoom, layout.minZoom, layout.maxZoom);
  let step = 0.25;
  if (safeZoom > 4 || (safeZoom === 4 && direction === 1)) {
    step = 1;
  } else if (safeZoom > 2 || (safeZoom === 2 && direction === 1)) {
    step = 0.5;
  }
  const next = Number((safeZoom + direction * step).toFixed(2));
  return clampZoom(next, layout.minZoom, layout.maxZoom);
}

export function computeWheelZoom(
  currentZoom: number,
  deltaY: number,
  deltaMode: number,
  stageHeight: number,
  layout: FittedLayout
): number {
  if (!Number.isFinite(deltaY) || deltaY === 0) return currentZoom;

  let deltaPx = deltaY;
  if (deltaMode === 1) {
    deltaPx = deltaY * 16;
  } else if (deltaMode === 2) {
    deltaPx = deltaY * Math.max(200, stageHeight);
  }

  const clampedDelta = Math.max(-240, Math.min(240, deltaPx));
  const rawNext = currentZoom * Math.exp(-clampedDelta * 0.0022);

  // Snap smoothly back to 100% Fit when returning from a zoomed state.
  if (
    currentZoom !== 1 &&
    ((currentZoom > 1 && rawNext <= 1 && rawNext >= 0.9) ||
      (currentZoom < 1 && rawNext >= 1 && rawNext <= 1.1) ||
      Math.abs(rawNext - 1) < 0.015)
  ) {
    return 1;
  }

  return clampZoom(Number(rawNext.toFixed(3)), layout.minZoom, layout.maxZoom);
}

export function computeDoubleClickTarget(
  state: ViewportState,
  layout: FittedLayout
): number {
  if (!isAtFit(state)) {
    return 1;
  }
  if (layout.actualSizeZoom > 1.35 && layout.actualSizeZoom <= 4) {
    return clampZoom(Number(layout.actualSizeZoom.toFixed(2)), layout.minZoom, layout.maxZoom);
  }
  return clampZoom(2, layout.minZoom, layout.maxZoom);
}

export function panByOffset(
  state: ViewportState,
  dx: number,
  dy: number,
  layout: FittedLayout,
  stage: Dimensions
): ViewportState {
  return {
    zoom: state.zoom,
    pan: clampPan({ x: state.pan.x + dx, y: state.pan.y + dy }, state.zoom, layout, stage),
  };
}

export function isEditableKeyboardTarget(target: unknown): boolean {
  if (!target || typeof target !== "object") return false;
  const el = target as {
    tagName?: unknown;
    isContentEditable?: unknown;
    closest?: (selector: string) => unknown;
  };
  if (typeof el.tagName === "string") {
    const tag = el.tagName.toUpperCase();
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") {
      return true;
    }
  }
  if (el.isContentEditable === true) {
    return true;
  }
  if (typeof el.closest === "function") {
    if (el.closest('[contenteditable="true"], [contenteditable=""]')) {
      return true;
    }
  }
  return false;
}

export function resolveLightboxKeyAction(
  event: KeyEventLike,
  context: KeyContext
): LightboxKeyAction | null {
  if (event.defaultPrevented || isEditableKeyboardTarget(event.target)) {
    return null;
  }

  const key = event.key;
  const lower = key.toLowerCase();
  const hasPrimaryMod = Boolean(event.ctrlKey || event.metaKey);

  if (event.altKey) {
    return null;
  }

  if (key === "+" || key === "=" || event.code === "NumpadAdd") {
    return { type: "zoom-in", preventDefault: true };
  }
  if (key === "-" || key === "_" || event.code === "NumpadSubtract") {
    return { type: "zoom-out", preventDefault: true };
  }
  if ((key === "0" || event.code === "Numpad0") && !event.shiftKey) {
    return { type: "zoom-fit", preventDefault: true };
  }
  if ((key === "1" || event.code === "Numpad1") && !hasPrimaryMod && !event.shiftKey) {
    return { type: "zoom-actual", preventDefault: true };
  }

  if (hasPrimaryMod) {
    return null;
  }

  if (key === "Escape") {
    return { type: "close", preventDefault: true };
  }

  if (key === "ArrowLeft") {
    if (event.shiftKey && context.isPannable) {
      return { type: "pan", dx: KEYBOARD_PAN_STEP, dy: 0, preventDefault: true };
    }
    if (!event.shiftKey && context.index > 0) {
      return { type: "navigate", delta: -1, preventDefault: true };
    }
    return null;
  }

  if (key === "ArrowRight") {
    if (event.shiftKey && context.isPannable) {
      return { type: "pan", dx: -KEYBOARD_PAN_STEP, dy: 0, preventDefault: true };
    }
    if (!event.shiftKey && context.index < context.total - 1) {
      return { type: "navigate", delta: 1, preventDefault: true };
    }
    return null;
  }

  if (key === "ArrowUp" && context.isPannable) {
    return { type: "pan", dx: 0, dy: KEYBOARD_PAN_STEP, preventDefault: true };
  }

  if (key === "ArrowDown" && context.isPannable) {
    return { type: "pan", dx: 0, dy: -KEYBOARD_PAN_STEP, preventDefault: true };
  }

  if (key === "Home" && !event.shiftKey && context.index > 0) {
    return { type: "navigate", delta: -context.index, preventDefault: true };
  }

  if (key === "End" && !event.shiftKey && context.index < context.total - 1) {
    return { type: "navigate", delta: context.total - 1 - context.index, preventDefault: true };
  }

  if (lower === "i" && !event.shiftKey) {
    return { type: "toggle-exif", preventDefault: true };
  }

  if (lower === "f") {
    if (context.hasFavoriteHandler) {
      if (event.shiftKey) {
        return { type: "toggle-faces", preventDefault: true };
      }
      return context.favoriteBusy
        ? { type: "noop", preventDefault: true }
        : { type: "toggle-favorite", preventDefault: true };
    }
    return { type: "toggle-faces", preventDefault: true };
  }

  return null;
}

export function observeStageSize(
  element: { clientWidth: number; clientHeight: number },
  onResize: (size: Dimensions) => void
): () => void {
  const measure = () => {
    if (element.clientWidth > 0 && element.clientHeight > 0) {
      onResize({ width: element.clientWidth, height: element.clientHeight });
    }
  };
  measure();

  if (typeof ResizeObserver !== "undefined") {
    const observer = new ResizeObserver(measure);
    observer.observe(element as Element);
    return () => observer.disconnect();
  }

  if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
    window.addEventListener("resize", measure);
    return () => window.removeEventListener("resize", measure);
  }

  return () => {};
}
