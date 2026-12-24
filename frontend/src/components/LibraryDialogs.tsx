import { useEffect, useRef, useState, type ReactNode } from "react";
import { Album as AlbumIcon, ArrowLeft, Check, FolderMinus, Loader2, Plus, Search, ShieldCheck, Trash2, X } from "lucide-react";
import type { Album, FolderItem } from "../api/types";
import type { AlbumDialogState } from "../hooks/useLibrary";
import { folderName, photoCount } from "./libraryUtils";

export function Dialog({ title, onClose, busy, children }: {
  title: string; onClose: () => void; busy: boolean; children: ReactNode;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const node = ref.current!;
    node.showModal();
    node.querySelector("input")?.focus();
    return () => node.close();
  }, []);
  return (
    <dialog ref={ref} aria-labelledby="library-title" className="library-dialog"
      onCancel={e => { e.preventDefault(); if (!busy) onClose(); }}
      onClick={e => { if (e.target === ref.current && !busy) onClose(); }}>
      <div className="p-6">
        <div className="mb-4 flex items-center justify-between gap-3">
          <h2 id="library-title" className="text-xl font-semibold tracking-tight">{title}</h2>
          <button type="button" className="icon-btn" disabled={busy} onClick={onClose} aria-label="Close dialog"><X size={18}/></button>
        </div>
        {children}
      </div>
    </dialog>
  );
}

export function AlbumCover({ baseUrl, album }: { baseUrl: string; album: Album }) {
  return <span className="album-cover">
    {album.cover_photo_id != null
      ? <img className="size-full object-cover" alt="" src={`${baseUrl}/api/media/thumb/${album.cover_photo_id}`}/>
      : <AlbumIcon size={15}/>}
  </span>;
}

export function AlbumDialog({ baseUrl, state, albums, busy, error, onClose, onSubmit }: {
  baseUrl: string; state: AlbumDialogState; albums: Album[]; busy: boolean; error: string;
  onClose: () => void; onSubmit: (name: string, destination?: Album) => void;
}) {
  const [name, setName] = useState(state.action === "rename" ? state.album.name : "");
  const [search, setSearch] = useState("");
  const [newAlbum, setNewAlbum] = useState(false);
  const picking = state.action === "add" && albums.length > 0 && !newAlbum;
  const removing = state.action === "delete";
  const title = removing ? "Delete album?" : state.action === "rename" ? "Rename album"
    : picking ? "Add to album" : "New album";
  const options = albums.filter(a => a.name.toLocaleLowerCase().includes(search.trim().toLocaleLowerCase()));
  const count = "ids" in state ? state.ids.length : 0;
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => { if (!picking) input.current?.select(); }, [picking]);

  return <Dialog title={title} onClose={onClose} busy={busy}>
    {count > 0 && <p className="-mt-2 mb-4 text-sm text-zinc-400">{photoCount(count)} selected</p>}
    {picking ? <>
      {albums.length > 5 && <label className="field mb-2 flex items-center gap-2">
        <Search size={16}/><input className="min-w-0 flex-1 outline-none" aria-label="Find album"
          placeholder="Find an album" value={search} onChange={e => setSearch(e.target.value)}/>
      </label>}
      <button type="button" className="album-choice text-indigo-300" disabled={busy}
        onClick={() => { setName(search.trim()); setNewAlbum(true); }}>
        <span className="album-cover"><Plus size={17}/></span> New album
      </button>
      <div className="mt-2 max-h-[43vh] overflow-y-auto border-t border-white/10 pt-2">
        {options.map(album => <button type="button" className="album-choice" key={album.id}
          disabled={busy} onClick={() => onSubmit("", album)}>
          <AlbumCover baseUrl={baseUrl} album={album}/>
          <span className="truncate">{album.name}</span>
          <span className="ml-auto text-xs text-zinc-400">{album.photo_count.toLocaleString()}</span>
        </button>)}
        {!options.length && <p className="py-3 text-sm text-zinc-400">No albums match that name.</p>}
      </div>
    </> : <form onSubmit={e => { e.preventDefault(); if (removing || name.trim()) onSubmit(name.trim()); }}>
      {removing ? <p className="break-words text-sm leading-relaxed text-zinc-300">
        This removes <strong>“{state.album.name}”</strong> from Lumina. All photos stay in your library and on disk.
      </p> : <label className="block text-xs font-medium text-zinc-300">
        Album name
        <input ref={input} required maxLength={80} value={name} disabled={busy}
          onChange={e => setName(e.target.value)} placeholder="e.g. Weekend in Jaipur" className="field mt-2 w-full"/>
      </label>}
      <div className="mt-6 flex items-center justify-end gap-2">
        {newAlbum && <button className="icon-btn mr-auto" type="button" title="Choose an existing album" disabled={busy}
          onClick={() => setNewAlbum(false)}><ArrowLeft size={17}/></button>}
        <button className="surface-btn" type="button" onClick={onClose} disabled={busy}>Cancel</button>
        <button className={removing ? "danger-btn" : "primary-btn"} disabled={busy || (!removing && !name.trim())}>
          {busy ? <Loader2 size={15} className="animate-spin"/> : removing ? <Trash2 size={15}/> : <Check size={15}/>}
          {removing ? "Delete album" : state.action === "rename" ? "Save name" : count ? "Create and add" : "Create album"}
        </button>
      </div>
    </form>}
    {error && <p role="alert" className="mt-3 text-sm text-rose-300">{error}</p>}
  </Dialog>;
}

export function RemoveFolderDialog({ folder, busy, onClose, onConfirm }: {
  folder: FolderItem; busy: boolean; onClose: () => void; onConfirm: () => void;
}) {
  return <Dialog title="Remove folder from Lumina?" busy={busy} onClose={onClose}>
    <p className="text-sm leading-relaxed text-zinc-300">
      This removes <strong className="break-all">{folderName(folder.path)}</strong> and its {photoCount(folder.photo_count)} from
      the library, including their favorites and album entries. Original files stay on disk.
    </p>
    <p className="my-4 break-all rounded-lg bg-black/20 p-3 text-xs text-zinc-400">{folder.path}</p>
    <div className="mt-6 flex justify-end gap-2">
      <button type="button" className="surface-btn" disabled={busy} onClick={onClose}>Cancel</button>
      <button type="button" className="danger-btn" disabled={busy} onClick={onConfirm}><FolderMinus size={16}/> Remove folder</button>
    </div>
  </Dialog>;
}

export function VerifyFolderDialog({ folder, busy, onClose, onConfirm }: {
  folder: FolderItem; busy: boolean; onClose: () => void; onConfirm: () => void;
}) {
  return <Dialog title="Verify file integrity?" busy={busy} onClose={onClose}>
    <p className="text-sm leading-relaxed text-zinc-300">
      Lumina will read every supported image in <strong className="break-all">{folderName(folder.path)}</strong> and
      compare its SHA-256 hash with the catalog, even when its size and date look unchanged.
    </p>
    <p className="my-4 break-all rounded-lg bg-black/20 p-3 text-xs text-zinc-400">{folder.path}</p>
    <p className="text-sm leading-relaxed text-zinc-400">
      This takes longer than a quick rescan. New and changed files are indexed and missing entries are removed
      from the catalog. Original files stay on disk.
    </p>
    <div className="mt-6 flex justify-end gap-2">
      <button type="button" className="surface-btn" disabled={busy} onClick={onClose}>Cancel</button>
      <button type="button" className="primary-btn" disabled={busy} onClick={onConfirm}>
        <ShieldCheck size={16}/> {busy ? "Queuing..." : "Verify files"}
      </button>
    </div>
  </Dialog>;
}
