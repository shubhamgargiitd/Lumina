import type { Density } from "../api/types";

const GAP = 8;
const HORIZONTAL_PADDING = 48;
const targetSizes = { compact: 144, comfortable: 202, large: 290 };

export function gridLayout(width: number, density: Density = "comfortable") {
  const available = Math.max(1, width - HORIZONTAL_PADDING);
  const columns = Math.max(1, Math.floor((available + GAP) / (targetSizes[density] + GAP)));
  return { columns, tileSize: (available - (columns - 1) * GAP) / columns, gap: GAP };
}

export function observeGridWidth(element: HTMLElement, setWidth: (width: number) => void) {
  const measure = () => { if (element.clientWidth > 0) setWidth(element.clientWidth); };
  measure();
  const observer = new ResizeObserver(measure);
  observer.observe(element);
  return () => observer.disconnect();
}
