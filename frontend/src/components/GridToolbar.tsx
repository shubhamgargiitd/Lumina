import {
  ArrowDownWideNarrow, ArrowUpWideNarrow, Check, CircleCheck, GitMerge, Grid2X2, Grid3X3,
  Heart, Images, Layers, Loader2, MinusCircle, Plus, ScanSearch, Square, X,
} from "lucide-react";
import type { Density, PhotoSummary } from "../api/types";
import { densities, favoriteOf, photoCount } from "./libraryUtils";

export interface GridActions {
  busy: boolean;
  favoriteOverrides: Map<number, boolean>;
  onFavorite: (ids: number[], value: boolean) => Promise<boolean>;
  onAddToAlbum: (ids: number[], done: () => void) => void;
  onRemoveFromAlbum?: (ids: number[]) => Promise<boolean>;
  onSimilar: (photo: PhotoSummary) => void;
}
export interface GridPreferences {
  canGroup: boolean;
  grouped: boolean;
  onToggleGroup: () => void;
  sort: "date_desc" | "date_asc";
  onToggleSort: () => void;
  density: Density;
  setDensity: (density: Density) => void;
}

export function GridToolbar({ controls, total, ranked, insideStack, onStart, stackCount, only, onOnly }: {
  controls: GridPreferences; total: number; ranked: boolean; insideStack: boolean;
  onStart: () => void; stackCount: number; only: boolean; onOnly: () => void;
}) {
  const { canGroup, grouped, sort, density, setDensity, onToggleGroup, onToggleSort } = controls;
  return <div className="grid-toolbar">
    <span className="grid-count" aria-live="polite">{only && !insideStack
      ? `${total.toLocaleString()} ${total === 1 ? "stack" : "stacks"}`
      : grouped && stackCount && !insideStack ? `${total.toLocaleString()} items` : photoCount(total)}</span>
    {grouped && !insideStack && (stackCount > 0 || only) && <button type="button" className="text-btn"
      aria-pressed={only} onClick={onOnly} title="Show only grouped stacks">
      <Layers size={14}/>{only ? "Show all photos" : `${stackCount.toLocaleString()} ${stackCount === 1 ? "stack" : "stacks"}`}
    </button>}
    <span className="flex-1"/>
    {canGroup && !insideStack && <button type="button" className="text-btn" aria-pressed={grouped}
      title="Group similar photos into stacks" onClick={onToggleGroup}>
      <span className="mini-switch" aria-hidden="true"/> {grouped ? "Grouped" : "Group similar"}
    </button>}
    {!insideStack && (ranked ? <span className="text-xs text-zinc-400">Best match</span>
      : <button type="button" className="text-btn" onClick={onToggleSort} title="Reverse date order">
        {sort === "date_desc" ? <ArrowDownWideNarrow size={15}/> : <ArrowUpWideNarrow size={15}/>}
        {sort === "date_desc" ? "Newest" : "Oldest"}
      </button>)}
    <div aria-label="Thumbnail size" role="group" className="density-control">
      {densities.map((size, i) => {
        const Icon = [Grid3X3, Grid2X2, Square][i];
        return <button type="button" key={size} aria-pressed={density === size}
          title={size[0].toUpperCase() + size.slice(1) + " thumbnails"} onClick={() => setDensity(size)}><Icon size={15}/></button>;
      })}
    </div>
    <button type="button" className="surface-btn" onClick={onStart} title="Select photos (Ctrl + click)">
      <CircleCheck size={15}/> Select
    </button>
  </div>;
}

export function SelectionToolbar({ actions, selected, total, pending, covers, onClose, onAll, onCompare, onCombine }: {
  actions: GridActions; selected: Map<number, PhotoSummary>; total: number; pending: boolean; covers: boolean;
  onClose: () => void; onAll: () => void; onCompare: () => void; onCombine?: () => void;
}) {
  const n = selected.size;
  const disabled = pending || actions.busy;
  const photos = Array.from(selected.values());
  const ids = Array.from(selected.keys());
  const favorites = n > 0 && photos.every(photo => favoriteOf(photo, actions.favoriteOverrides));
  return <div className="grid-toolbar selection-toolbar" role="region" aria-label="Selected photos">
    <button type="button" title="Cancel selection (Esc)" className="icon-btn" disabled={actions.busy} onClick={onClose}>
      <X size={16}/>
    </button>
    <strong aria-live="polite" className="text-[13px] font-medium text-indigo-100">{n.toLocaleString()} selected</strong>
    {pending ? <Loader2 className="animate-spin text-indigo-300" size={15}/> :
      <button type="button" disabled={disabled} className="text-btn" onClick={onAll}>{n === total ? "Clear selection" : "Select all"}</button>}
    {!n && !pending && <span className="text-xs text-zinc-400">
      {covers ? "Selecting a stack picks its cover only." : "Shift-click to select a range."}
    </span>}
    <span className="flex-1"/>
    {n > 0 && <>
      {n === 1 && <button className="text-btn" disabled={disabled} onClick={() => actions.onSimilar(photos[0])}>
        <ScanSearch size={15}/>Find similar
      </button>}
      {n >= 2 && n <= 4 && <button className="text-btn" disabled={disabled} onClick={onCompare}><Images size={15}/>Compare</button>}
      {n >= 2 && onCombine && <button className="text-btn" disabled={disabled} onClick={onCombine}>
        <GitMerge size={15}/>Combine photos
      </button>}
      <button className="text-btn" disabled={disabled} onClick={async () => {
        if (await actions.onFavorite(ids, !favorites)) onClose();
      }}>
        <Heart size={15} className={favorites ? "fill-rose-300 text-rose-300" : ""}/>{favorites ? "Unfavorite" : "Favorite"}
      </button>
      {actions.onRemoveFromAlbum && <button className="text-btn" disabled={disabled}
        onClick={async () => { if (await actions.onRemoveFromAlbum!(ids)) onClose(); }}>
        <MinusCircle size={15}/>Remove from album
      </button>}
      <button className="primary-btn" disabled={disabled} onClick={() => actions.onAddToAlbum(ids, onClose)}>
        {actions.busy ? <Check size={15}/> : <Plus size={15}/>}Add to album
      </button>
    </>}
  </div>;
}
