import { Album, ArrowLeft, FolderPlus, Heart, Image, Search, ShieldCheck } from "lucide-react";
import type { PhotoFilter } from "../api/types";

export function EmptyGallery({ filter, refined, onAdd, onClear, onLibrary }: {
  filter: PhotoFilter; refined: boolean; onAdd: () => void; onClear: () => void; onLibrary: () => void;
}) {
  const album = !refined && filter.album_id;
  const favorites = !refined && filter.favorite;
  const similar = !!filter.similar_to;
  const folder = !refined && filter.folder_id;
  const filtered = refined || filter.person_id || filter.trip_id || filter.category || filter.scene_cluster_id || similar;
  const Icon = album ? Album : favorites ? Heart : filtered ? Search : Image;
  const intro = !album && !favorites && !folder && !filtered;
  return <section className="empty-gallery">
    <div className="empty-emblem"><Icon size={33} strokeWidth={1.55}/></div>
    <h2>{album ? "Your album is empty" : favorites ? "No favorites yet" : folder ? "No photos in this folder"
      : filtered ? "No matching photos" : "Bring your photos together"}</h2>
    <p>{album ? "Select photos in your library, then choose Add to album to put them here."
      : favorites ? "Click the heart on a photo or press F in the viewer to save it here."
      : folder ? "Scanned photos will appear here. Check the folder connection or rescan it from the sidebar."
      : filtered ? (similar && !refined ? "Finish scanning to find visually similar shots." : "Try a different search or clear your filters to see more photos.")
      : "Choose a folder to start exploring your photos by people, places and moments."}</p>
    {intro ? <>
      <button type="button" className="primary-btn" onClick={onAdd}><FolderPlus size={17}/> Add photo folder</button>
      <span className="inline-flex items-center gap-1.5 text-xs text-zinc-500"><ShieldCheck size={14}/>Photos stay on this device</span>
    </> : <button className="surface-btn" type="button" onClick={refined ? onClear : onLibrary}>
      <ArrowLeft size={15}/>{refined ? "Clear search and filters" : "Browse all photos"}
    </button>}
  </section>;
}
