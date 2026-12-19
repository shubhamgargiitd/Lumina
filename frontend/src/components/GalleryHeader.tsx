import { useEffect, useRef, useState } from "react";
import { ArrowLeft, Check, ChevronDown, Ellipsis, FileText, Pencil, Search, SlidersHorizontal, Sparkles, Trash2, X } from "lucide-react";
import type { Album, PersonCluster, PhotoFilter, PhotoSummary, SearchMode } from "../api/types";
import { filterTags } from "./libraryUtils";

type Menu = "mode" | "filters" | "album";

function Presence({ name, value, onChange }: {
  name: string; value?: boolean; onChange: (value?: boolean) => void;
}) {
  return <label className="flex items-center justify-between gap-3">
    {name}
    <select className="field w-36" value={value == null ? "" : String(value)}
      onChange={e => onChange(e.target.value === "" ? undefined : e.target.value === "true")}>
      <option value="">Any</option><option value="true">With {name.toLowerCase()}</option>
      <option value="false">No {name.toLowerCase()}</option>
    </select>
  </label>;
}

function FilterPanel({ filters, scope, people, apply }: {
  filters: PhotoFilter; scope: PhotoFilter; people: readonly PersonCluster[]; apply: (filters: PhotoFilter) => void;
}) {
  const [draft, setDraft] = useState(filters);
  const invalid = Boolean(draft.date_from && draft.date_to && draft.date_from > draft.date_to);
  return <form className="pop-panel filter-panel" aria-label="Filter photos" onSubmit={e => {
    e.preventDefault();
    if (!invalid) apply({ ...draft, camera: draft.camera?.trim() || undefined });
  }}>
    <div className="flex items-center justify-between">
      <strong className="text-sm text-zinc-100">Filter photos</strong>
      <button type="button" className="text-xs text-indigo-300 hover:text-indigo-200" onClick={() => setDraft({})}>Reset</button>
    </div>
    <div className="grid grid-cols-2 gap-3">
      <label>From<input className="field mt-1.5 w-full" type="date" title="From date" value={draft.date_from ?? ""}
        onChange={e => setDraft({ ...draft, date_from: e.target.value || undefined })}/></label>
      <label>To<input className="field mt-1.5 w-full" type="date" title="To date" value={draft.date_to ?? ""}
        onChange={e => setDraft({ ...draft, date_to: e.target.value || undefined })}/></label>
    </div>
    {invalid && <p role="alert" className="text-xs text-rose-300">Choose an end date on or after the start date.</p>}
    <label className="flex items-center justify-between">
      Orientation
      <select className="field w-36" value={draft.orientation ?? ""} onChange={e => setDraft({
        ...draft, orientation: e.target.value as PhotoFilter["orientation"] || undefined,
      })}>
        <option value="">Any</option><option value="landscape">Landscape</option>
        <option value="portrait">Portrait</option><option value="square">Square</option>
      </select>
    </label>
    <Presence name="Faces" value={draft.has_faces} onChange={has_faces => setDraft({ ...draft, has_faces })}/>
    <Presence name="Location" value={draft.has_gps} onChange={has_gps => setDraft({ ...draft, has_gps })}/>
    {scope.person_id == null && people.length > 0 && <label className="flex items-center justify-between gap-3">
      Person
      <select aria-label="Filter by person" className="field w-36" value={draft.person_id ?? ""}
        onChange={e => setDraft({ ...draft, person_id: e.target.value ? Number(e.target.value) : undefined })}>
        <option value="">Anyone</option>
        {people.map(p => <option key={p.id} value={p.id}>{p.name}</option>)}
      </select>
    </label>}
    <label className="flex items-center justify-between gap-3">
      Camera
      <input type="text" aria-label="Filter by camera or lens" maxLength={128} placeholder="Make, model, lens"
        className="field w-36" value={draft.camera ?? ""}
        onChange={e => setDraft({ ...draft, camera: e.target.value || undefined })}/>
    </label>
    {!scope.favorite && <label className="flex items-center gap-2.5">
      <input type="checkbox" checked={!!draft.favorite}
        onChange={e => setDraft({ ...draft, favorite: e.target.checked || undefined })}/>Favorites only
    </label>}
    {!scope.album_id && <label className="flex items-center gap-2.5">
      <input type="checkbox" checked={!!draft.unfiled}
        onChange={e => setDraft({ ...draft, unfiled: e.target.checked || undefined })}/>Not in an album
    </label>}
    <button type="submit" className="primary-btn w-full" disabled={invalid}>Apply filters</button>
  </form>;
}

export function GalleryHeader({ title, baseUrl, scope, album, people = [], similar, query, onQuery, mode, setMode,
  filters, setFilters, onBack, onEdit, onDelete, blocked }: {
  title: string; baseUrl: string; scope: PhotoFilter; album?: Album; people?: readonly PersonCluster[]; similar: PhotoSummary | null;
  query: string; onQuery: (v: string) => void; mode: SearchMode; setMode: (v: SearchMode) => void;
  filters: PhotoFilter; setFilters: (v: PhotoFilter) => void; onBack: () => void;
  onEdit: (album: Album) => void; onDelete: (album: Album) => void; blocked: boolean;
}) {
  const [menu, setMenu] = useState<Menu | null>(null);
  const header = useRef<HTMLElement>(null);
  const input = useRef<HTMLInputElement>(null);
  const tags = filterTags(filters, people);
  function toggle(next: Menu) { setMenu(prev => prev === next ? null : next); }

  useEffect(() => { setMenu(null); }, [scope, blocked, similar]);
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (blocked || e.defaultPrevented || e.isComposing) return;
      if (e.key === "Escape" && menu) {
        e.preventDefault();
        header.current?.querySelector<HTMLButtonElement>('[aria-expanded="true"]')?.focus();
        setMenu(null);
      } else if (((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "f") ||
        (e.key === "/" && !e.ctrlKey && !e.metaKey && !e.altKey &&
          !(e.target instanceof Element && e.target.closest("input, select, textarea, [contenteditable]")))) {
        if (!input.current) return;
        e.preventDefault();
        setMenu(null);
        input.current.select();
      }
    }
    function outside(e: Event) {
      if (menu && e.target instanceof Element && !e.target.closest("[data-gallery-menu]")) setMenu(null);
    }
    window.addEventListener("keydown", onKey);
    document.addEventListener("pointerdown", outside);
    document.addEventListener("focusin", outside);
    return () => {
      window.removeEventListener("keydown", onKey);
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("focusin", outside);
    };
  }, [menu, blocked]);

  return <header className="gallery-heading" ref={header}>
    <div className="flex min-w-0 items-center gap-2">
      {(similar || scope.label) && <button type="button" title={similar ? "Back to previous photos" : "Back to library"}
        className="icon-btn" onClick={onBack}><ArrowLeft size={18}/></button>}
      {similar && <img alt="" className="size-9 rounded-md object-cover" src={baseUrl + similar.thumbnail_url}/>}
      <h1 title={similar ? "Closest matches to " + similar.file_name : title} className="truncate">{title}</h1>
      {album && <div className="relative" data-gallery-menu="">
        <button className="icon-btn" title="Manage album" aria-expanded={menu === "album"}
          type="button" onClick={() => toggle("album")}><Ellipsis size={19}/></button>
        {menu === "album" && <div className="pop-panel left-0 w-44">
          <button type="button" onClick={() => { setMenu(null); onEdit(album); }}><Pencil size={15}/>Rename album</button>
          <button type="button" className="text-rose-300" onClick={() => { setMenu(null); onDelete(album); }}><Trash2 size={15}/>Delete album</button>
        </div>}
      </div>}
    </div>
    <div className="ml-auto flex min-w-0 items-center gap-2">
      {!similar && <div className="gallery-search">
        <div className="relative" data-gallery-menu="">
          <button type="button" className="search-mode" title="Search mode" aria-expanded={menu === "mode"} onClick={() => toggle("mode")}>
            {mode === "description" ? <Search size={16}/> : <FileText size={16}/>}<ChevronDown size={12}/>
          </button>
          {menu === "mode" && <div className="pop-panel left-0 w-52">
            {(["description", "filename"] as const).map(key => <button key={key} type="button"
              onClick={() => { setMode(key); setMenu(null); input.current?.focus(); }}>
              {key === "description" ? <Sparkles size={15}/> : <FileText size={15}/>}
              {key === "description" ? "By description" : "By file name"}
              {mode === key && <Check className="ml-auto text-indigo-300" size={15}/>}
            </button>)}
          </div>}
        </div>
        <input ref={input} type="text" aria-label={mode === "description" ? "Search by description" : "Search by file name"}
          autoComplete="off" placeholder={mode === "description" ? "Search by description" : "Search file names"}
          value={query} maxLength={512} onChange={e => onQuery(e.target.value)}
          onKeyDown={e => { if (e.key === "Escape") { e.preventDefault(); onQuery(""); input.current?.blur(); } }}/>
        {query ? <button className="icon-btn" title="Clear search" onClick={() => { onQuery(""); input.current?.focus(); }}><X size={14}/></button>
          : <kbd>/</kbd>}
      </div>}
      <div className="relative" data-gallery-menu="">
        <button type="button" aria-expanded={menu === "filters"} className="surface-btn" onClick={() => toggle("filters")}>
          <SlidersHorizontal size={15}/> Filters {tags.length > 0 && <span className="badge-count">{tags.length}</span>}
        </button>
        {menu === "filters" && <FilterPanel scope={scope} people={people} filters={filters} apply={next => { setFilters(next); setMenu(null); }}/>}
      </div>
    </div>
    {tags.length > 0 && <div className="flex w-full flex-wrap items-center gap-2 pt-0.5">
      {tags.map(({key, label}) => <button className="filter-tag" key={key} onClick={() => {
        const next = { ...filters };
        delete next[key];
        setFilters(next);
      }}>{label}<X size={12}/></button>)}
      <button type="button" onClick={() => setFilters({})} className="px-1 text-xs text-zinc-400 hover:text-white">Clear filters</button>
    </div>}
  </header>;
}
