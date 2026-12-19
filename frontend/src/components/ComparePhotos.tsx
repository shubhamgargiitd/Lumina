import { useEffect, useRef, useState } from "react";
import { Heart, ImageOff, X, ZoomIn, ZoomOut } from "lucide-react";
import type { PhotoSummary } from "../api/types";
import { displayDate, favoriteOf } from "./libraryUtils";

export function ComparePhotos({ photos, baseUrl, overrides, onFavorite, busy, onClose }: {
  photos: PhotoSummary[]; baseUrl: string; overrides: Map<number, boolean>; busy: boolean;
  onFavorite: (ids: number[], value: boolean) => Promise<boolean>; onClose: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [zoomed, setZoomed] = useState(false);
  const [failed, setFailed] = useState<number[]>([]);
  useEffect(() => {
    const element = dialog.current!;
    element.showModal();
    return () => element.close();
  }, []);

  return <dialog aria-label="Compare photos" ref={dialog} className="compare-dialog" onCancel={onClose}>
    <div className="flex h-full flex-col">
      <div className="mb-4 flex items-center gap-4">
        <h2 className="mr-auto text-lg font-semibold tracking-tight">Compare photos</h2>
        {zoomed && <span className="text-xs text-zinc-400">Move across either photo to inspect the same area.</span>}
        <button className="surface-btn" aria-pressed={zoomed} onClick={() => setZoomed(v => !v)}>
          {zoomed ? <ZoomOut size={15}/> : <ZoomIn size={15}/>}{zoomed ? "Fit" : "Zoom together"}
        </button>
        <button type="button" className="icon-btn" aria-label="Close comparison" onClick={onClose}><X size={20}/></button>
      </div>
      <div className={`grid min-h-0 flex-1 gap-3 ${photos.length === 3 ? "grid-cols-3" : "grid-cols-2"} ${photos.length === 4 ? "grid-rows-2" : "grid-rows-1"}`}>
        {photos.map(photo => {
          const favorite = favoriteOf(photo, overrides);
          return <div key={photo.id} className="flex min-h-0 flex-col overflow-hidden rounded-xl border border-white/10 bg-zinc-900">
            <div className="relative flex min-h-0 flex-1 items-center justify-center overflow-hidden bg-black/60">
              {failed.includes(photo.id)
                ? <p className="flex gap-2 text-sm text-zinc-400"><ImageOff size={18}/>Photo unavailable</p>
                : <img alt={photo.file_name} src={`${baseUrl}/api/media/full/${photo.id}`}
                  onError={() => setFailed(prev => [...prev, photo.id])}
                  draggable={false} className={`max-h-full max-w-full ${zoomed ? "cursor-zoom-out" : "cursor-zoom-in"}`}
                  onClick={() => setZoomed(v => !v)}
                  onPointerMove={event => {
                    const img = event.currentTarget;
                    if (!img.offsetWidth || !img.offsetHeight) return;
                    const area = img.parentElement!.getBoundingClientRect();
                    const x = (event.clientX - area.left - (area.width - img.offsetWidth) / 2) / img.offsetWidth;
                    const y = (event.clientY - area.top - (area.height - img.offsetHeight) / 2) / img.offsetHeight;
                    dialog.current?.style.setProperty("--point", `${100 * Math.min(1, Math.max(0, x))}% ${100 * Math.min(1, Math.max(0, y))}%`);
                  }}
                  style={{ transform: zoomed ? "scale(2.5)" : "none", transformOrigin: "var(--point, center)" }}/>}
            </div>
            <div className="flex items-center justify-between gap-3 px-4 py-3">
              <div className="min-w-0">
                <p className="truncate text-sm font-medium" title={photo.file_name}>{photo.file_name}</p>
                <div className="mt-0.5 truncate text-xs text-zinc-400">
                  {photo.width && photo.height ? `${photo.width} × ${photo.height} · ` : ""}{displayDate(photo.effective_at)}
                </div>
              </div>
              <button type="button" title={favorite ? "Remove from favorites" : "Add to favorites"}
                className="icon-btn" aria-pressed={favorite} disabled={busy} onClick={() => void onFavorite([photo.id], !favorite)}>
                <Heart size={18} className={favorite ? "fill-rose-400 text-rose-400" : ""}/>
              </button>
            </div>
          </div>;
        })}
      </div>
    </div>
  </dialog>;
}
