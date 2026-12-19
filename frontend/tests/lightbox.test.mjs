import assert from "node:assert/strict";
import test from "node:test";
import {
  clampPan,
  clampZoom,
  computeDoubleClickTarget,
  computeFittedLayout,
  computeSteppedZoom,
  computeWheelZoom,
  isAtActualSize,
  isAtFit,
  isEditableKeyboardTarget,
  isImagePannable,
  observeStageSize,
  panByOffset,
  resolveImageDimensions,
  resolveLightboxKeyAction,
  zoomAtPoint,
} from "../src/components/lightboxViewport.ts";

function withGlobals(t, overrides) {
  const prev = new Map();
  for (const [key, val] of Object.entries(overrides)) {
    prev.set(key, Object.getOwnPropertyDescriptor(globalThis, key));
    globalThis[key] = val;
  }
  t.after(() => {
    for (const [key, desc] of prev.entries()) {
      if (desc) Object.defineProperty(globalThis, key, desc);
      else delete globalThis[key];
    }
  });
}

test("resolveImageDimensions prefers natural size except 1x1 stub with richer detail dimensions", () => {
  assert.deepEqual(
    resolveImageDimensions({ width: 4000, height: 3000 }, { width: 1000, height: 750 }),
    { width: 4000, height: 3000 }
  );
  assert.deepEqual(
    resolveImageDimensions({ width: 1, height: 1 }, { width: 100, height: 100 }),
    { width: 100, height: 100 }
  );
  assert.deepEqual(
    resolveImageDimensions(null, { width: 1920, height: 1080 }),
    { width: 1920, height: 1080 }
  );
  assert.equal(resolveImageDimensions(null, null), null);
});

test("computeFittedLayout fits large photos without upscaling small ones and exposes 1:1 actual size", () => {
  const stage = { width: 1000, height: 700 };

  const large = computeFittedLayout(stage, { width: 4000, height: 2000 });
  assert.equal(large.width, 1000);
  assert.equal(large.height, 500);
  assert.equal(large.fitScale, 0.25);
  assert.equal(large.actualSizeZoom, 4);
  assert.equal(large.maxZoom, 8);
  assert.equal(isAtActualSize(4, large), true);

  const tall = computeFittedLayout(stage, { width: 1200, height: 2800 });
  assert.equal(tall.fitScale, 0.25);
  assert.equal(tall.width, 300);
  assert.equal(tall.height, 700);
  assert.equal(tall.actualSizeZoom, 4);

  const small = computeFittedLayout(stage, { width: 320, height: 240 });
  assert.equal(small.fitScale, 1);
  assert.equal(small.width, 320);
  assert.equal(small.height, 240);
  assert.equal(small.actualSizeZoom, 1);
  assert.equal(small.maxZoom, 4);
});

test("clampPan keeps image centered when smaller than stage and clamps within overflow bounds", () => {
  const stage = { width: 1000, height: 700 };
  const layout = computeFittedLayout(stage, { width: 2000, height: 1000 }); // base 1000x500

  assert.deepEqual(clampPan({ x: 150, y: -90 }, 1, layout, stage), { x: 0, y: 0 });
  assert.equal(isImagePannable(1, layout, stage), false);

  // At 2x zoom: scaled 2000x1000 -> maxPanX = 500, maxPanY = 150
  assert.equal(isImagePannable(2, layout, stage), true);
  assert.deepEqual(clampPan({ x: 900, y: -400 }, 2, layout, stage), { x: 500, y: -150 });
  assert.deepEqual(clampPan({ x: -120, y: 80 }, 2, layout, stage), { x: -120, y: 80 });

  // Closing/opening EXIF drawer narrows stageWidth -> pan re-clamps safely
  const narrowedStage = { width: 680, height: 700 };
  const narrowedLayout = computeFittedLayout(narrowedStage, { width: 2000, height: 1000 }); // base 680x340
  // At 2x zoom on narrowed stage: scaled 1360x680 -> maxPanX = 340, maxPanY = 0
  assert.deepEqual(clampPan({ x: 500, y: -150 }, 2, narrowedLayout, narrowedStage), {
    x: 340,
    y: 0,
  });
});

test("zoomAtPoint preserves image point under cursor and clamps on zoom out", () => {
  const stage = { width: 1000, height: 600 };
  const layout = computeFittedLayout(stage, { width: 2000, height: 1200 }); // base 1000x600

  // Zoom 1x -> 2x anchored 200px right and 100px below center
  const zoomedIn = zoomAtPoint(
    { zoom: 1, pan: { x: 0, y: 0 } },
    2,
    { x: 200, y: 100 },
    layout,
    stage
  );
  assert.equal(zoomedIn.zoom, 2);
  assert.deepEqual(zoomedIn.pan, { x: -200, y: -100 });

  // Zooming back to 1x recenters cleanly to {0, 0}
  const zoomedOut = zoomAtPoint(zoomedIn, 1, { x: 200, y: 100 }, layout, stage);
  assert.equal(zoomedOut.zoom, 1);
  assert.deepEqual(zoomedOut.pan, { x: 0, y: 0 });
  assert.equal(isAtFit(zoomedOut), true);
});

test("computeWheelZoom normalizes delta modes, snaps cleanly back to 1, and leaves 1 smoothly", () => {
  const layout = computeFittedLayout({ width: 1000, height: 700 }, { width: 4000, height: 2800 });

  // Subtle trackpad scroll starting from 1.0 must leave 1.0
  const gentleZoomIn = computeWheelZoom(1, -8, 0, 700, layout);
  assert.ok(gentleZoomIn > 1);

  // Line-mode scroll (Firefox / mouse wheel) zooms in proportionally
  const lineZoomIn = computeWheelZoom(1, -3, 1, 700, layout);
  assert.ok(lineZoomIn > 1.08);

  // Returning across 1.0 snaps cleanly to 1.0
  const snapBack = computeWheelZoom(1.03, 20, 0, 700, layout);
  assert.equal(snapBack, 1);

  // Respects min/max bounds
  assert.equal(computeWheelZoom(0.5, 200, 0, 700, layout), 0.5);
  assert.equal(computeWheelZoom(layout.maxZoom, -200, 0, 700, layout), layout.maxZoom);
});

test("computeSteppedZoom and computeDoubleClickTarget handle Fit, 1:1, and reset", () => {
  const stage = { width: 1000, height: 700 };
  const layout = computeFittedLayout(stage, { width: 3000, height: 2100 }); // actualSizeZoom = 3

  assert.equal(computeSteppedZoom(1, 1, layout), 1.25);
  assert.equal(computeSteppedZoom(1.25, -1, layout), 1);
  assert.equal(computeSteppedZoom(2, 1, layout), 2.5);
  assert.equal(computeSteppedZoom(4, 1, layout), 5);
  assert.equal(clampZoom(Number.NaN, layout.minZoom, layout.maxZoom), 1);

  // Double click from Fit jumps to 1:1 actual size (when 1.35 < actual <= 4)
  assert.equal(computeDoubleClickTarget({ zoom: 1, pan: { x: 0, y: 0 } }, layout), 3);

  // Double click when zoomed or panned resets to Fit (1)
  assert.equal(computeDoubleClickTarget({ zoom: 2.2, pan: { x: 0, y: 0 } }, layout), 1);
  assert.equal(computeDoubleClickTarget({ zoom: 1, pan: { x: 10, y: 0 } }, layout), 1);

  // Huge photo (actualSizeZoom > 4) double clicks to 2x instead of jumping straight to 10x
  const hugeLayout = computeFittedLayout(stage, { width: 10000, height: 7000 });
  assert.equal(computeDoubleClickTarget({ zoom: 1, pan: { x: 0, y: 0 } }, hugeLayout), 2);
});

test("panByOffset respects overflow boundaries", () => {
  const stage = { width: 800, height: 600 };
  const layout = computeFittedLayout(stage, { width: 1600, height: 1200 }); // base 800x600
  const panned = panByOffset({ zoom: 2, pan: { x: 0, y: 0 } }, -500, 120, layout, stage);
  assert.deepEqual(panned, { zoom: 2, pan: { x: -400, y: 120 } });
});

test("resolveLightboxKeyAction handles zoom, pan, navigation, favorite vs faces, and input guards", () => {
  const baseCtx = {
    index: 2,
    total: 5,
    hasFavoriteHandler: false,
    favoriteBusy: false,
    isPannable: false,
  };

  // Focused inputs & contenteditable must block global shortcuts
  assert.equal(isEditableKeyboardTarget({ tagName: "input" }), true);
  assert.equal(isEditableKeyboardTarget({ tagName: "TEXTAREA" }), true);
  assert.equal(isEditableKeyboardTarget({ isContentEditable: true }), true);
  assert.equal(
    isEditableKeyboardTarget({ tagName: "DIV", closest: () => ({}) }),
    true
  );
  assert.equal(
    resolveLightboxKeyAction({ key: "ArrowRight", target: { tagName: "INPUT" } }, baseCtx),
    null
  );
  assert.equal(
    resolveLightboxKeyAction({ key: "Escape", defaultPrevented: true }, baseCtx),
    null
  );

  // Zoom shortcuts (including Ctrl/Cmd + = / - / 0, while leaving Ctrl+F untouched)
  assert.deepEqual(resolveLightboxKeyAction({ key: "+" }, baseCtx), {
    type: "zoom-in",
    preventDefault: true,
  });
  assert.deepEqual(resolveLightboxKeyAction({ key: "=", ctrlKey: true }, baseCtx), {
    type: "zoom-in",
    preventDefault: true,
  });
  assert.deepEqual(resolveLightboxKeyAction({ key: "-" }, baseCtx), {
    type: "zoom-out",
    preventDefault: true,
  });
  assert.deepEqual(resolveLightboxKeyAction({ key: "0" }, baseCtx), {
    type: "zoom-fit",
    preventDefault: true,
  });
  assert.deepEqual(resolveLightboxKeyAction({ key: "1" }, baseCtx), {
    type: "zoom-actual",
    preventDefault: true,
  });
  assert.equal(resolveLightboxKeyAction({ key: "f", ctrlKey: true }, baseCtx), null);
  assert.equal(resolveLightboxKeyAction({ key: "ArrowLeft", altKey: true }, baseCtx), null);

  // Navigation bounds & Home/End
  assert.deepEqual(resolveLightboxKeyAction({ key: "ArrowLeft" }, baseCtx), {
    type: "navigate",
    delta: -1,
    preventDefault: true,
  });
  assert.deepEqual(resolveLightboxKeyAction({ key: "ArrowRight" }, baseCtx), {
    type: "navigate",
    delta: 1,
    preventDefault: true,
  });
  assert.deepEqual(resolveLightboxKeyAction({ key: "Home" }, baseCtx), {
    type: "navigate",
    delta: -2,
    preventDefault: true,
  });
  assert.deepEqual(resolveLightboxKeyAction({ key: "End" }, baseCtx), {
    type: "navigate",
    delta: 2,
    preventDefault: true,
  });
  assert.equal(
    resolveLightboxKeyAction({ key: "ArrowLeft" }, { ...baseCtx, index: 0 }),
    null
  );
  assert.equal(
    resolveLightboxKeyAction({ key: "ArrowRight" }, { ...baseCtx, index: 4 }),
    null
  );

  // Keyboard panning when zoomed & pannable
  assert.deepEqual(
    resolveLightboxKeyAction(
      { key: "ArrowRight", shiftKey: true },
      { ...baseCtx, isPannable: true }
    ),
    { type: "pan", dx: -80, dy: 0, preventDefault: true }
  );
  assert.deepEqual(
    resolveLightboxKeyAction(
      { key: "ArrowLeft", shiftKey: true },
      { ...baseCtx, isPannable: true }
    ),
    { type: "pan", dx: 80, dy: 0, preventDefault: true }
  );
  assert.deepEqual(
    resolveLightboxKeyAction({ key: "ArrowUp" }, { ...baseCtx, isPannable: true }),
    { type: "pan", dx: 0, dy: 80, preventDefault: true }
  );
  assert.deepEqual(
    resolveLightboxKeyAction({ key: "ArrowDown" }, { ...baseCtx, isPannable: true }),
    { type: "pan", dx: 0, dy: -80, preventDefault: true }
  );
  assert.equal(resolveLightboxKeyAction({ key: "ArrowUp" }, baseCtx), null);

  // Numpad & Cmd+1 preservation
  assert.deepEqual(resolveLightboxKeyAction({ key: "+", code: "NumpadAdd" }, baseCtx), {
    type: "zoom-in",
    preventDefault: true,
  });
  assert.deepEqual(resolveLightboxKeyAction({ key: "0", code: "Numpad0" }, baseCtx), {
    type: "zoom-fit",
    preventDefault: true,
  });
  assert.equal(resolveLightboxKeyAction({ key: "1", metaKey: true }, baseCtx), null);

  // Legacy mode (no onToggleFavorite): F preserves face overlay toggle
  assert.deepEqual(resolveLightboxKeyAction({ key: "f" }, baseCtx), {
    type: "toggle-faces",
    preventDefault: true,
  });

  // Favorite-enabled mode: F toggles favorite unless busy, Shift+F toggles faces
  const favCtx = { ...baseCtx, hasFavoriteHandler: true };
  assert.deepEqual(resolveLightboxKeyAction({ key: "f" }, favCtx), {
    type: "toggle-favorite",
    preventDefault: true,
  });
  assert.deepEqual(resolveLightboxKeyAction({ key: "F", shiftKey: true }, favCtx), {
    type: "toggle-faces",
    preventDefault: true,
  });
  assert.deepEqual(
    resolveLightboxKeyAction({ key: "f" }, { ...favCtx, favoriteBusy: true }),
    { type: "noop", preventDefault: true }
  );

  // EXIF & Escape
  assert.deepEqual(resolveLightboxKeyAction({ key: "i" }, favCtx), {
    type: "toggle-exif",
    preventDefault: true,
  });
  assert.deepEqual(resolveLightboxKeyAction({ key: "Escape" }, favCtx), {
    type: "close",
    preventDefault: true,
  });
});

test("observeStageSize measures immediately, reacts to resize/drawer, and disconnects cleanly", (t) => {
  let onResizeCallback;
  let observedEl;
  let disconnected = false;

  withGlobals(t, {
    ResizeObserver: class {
      constructor(cb) {
        onResizeCallback = cb;
      }
      observe(el) {
        observedEl = el;
      }
      disconnect() {
        disconnected = true;
      }
    },
  });

  const stageEl = { clientWidth: 960, clientHeight: 720 };
  const sizes = [];
  const stop = observeStageSize(stageEl, (size) => sizes.push(size));

  assert.equal(observedEl, stageEl);
  stageEl.clientWidth = 640; // e.g., EXIF drawer opened
  onResizeCallback();

  assert.deepEqual(sizes, [
    { width: 960, height: 720 },
    { width: 640, height: 720 },
  ]);

  stop();
  assert.equal(disconnected, true);
});
