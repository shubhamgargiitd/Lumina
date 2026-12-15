const GAP = 12;
const HORIZONTAL_PADDING = 48;
const TARGET_TILE = 220;

export function gridLayout(width: number) {
  const available = Math.max(1, width - HORIZONTAL_PADDING);
  const columns = Math.max(1, Math.floor((available + GAP) / (TARGET_TILE + GAP)));
  return { columns, tileSize: (available - (columns - 1) * GAP) / columns, gap: GAP };
}

export function observeGridWidth(element: HTMLElement, setWidth: (width: number) => void) {
  const measure = () => { if (element.clientWidth > 0) setWidth(element.clientWidth); };
  measure();
  const observer = new ResizeObserver(measure);
  observer.observe(element);
  return () => observer.disconnect();
}
