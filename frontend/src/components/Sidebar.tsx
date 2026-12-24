import { useState } from "react";
import {
  Album as AlbumIcon, Aperture, ChevronDown, Copy, Cpu, Folder, FolderPlus, Heart,
  Images, Layers, MapPin, PanelLeftClose, PanelLeftOpen, Plus, RefreshCw, Settings, ShieldCheck, Trash2, Users,
} from "lucide-react";
import type { Album, FolderItem, HealthResponse, Library, NavTab, PhotoFilter, StatsResponse } from "../api/types";
import { AlbumCover } from "./LibraryDialogs";
import { folderName } from "./libraryUtils";

interface SidebarProps {
  baseUrl: string;
  activeTab: NavTab;
  scope: PhotoFilter;
  onSelectTab: (tab: NavTab, scope?: PhotoFilter) => void;
  stats: StatsResponse | null;
  health: HealthResponse | null;
  library: Library;
  folders: FolderItem[];
  onAddFolder: () => void;
  onRescanFolder: (folderId: number) => void;
  onVerifyFolder: (folder: FolderItem) => void;
  onDeleteFolder: (folder: FolderItem) => void;
  onCreateAlbum: () => void;
  onSelectAlbum: (album: Album) => void;
  onOpenSettings: () => void;
}

export function Sidebar({
  baseUrl, activeTab, scope, onSelectTab, stats, health, library, folders,
  onAddFolder, onRescanFolder, onVerifyFolder, onDeleteFolder, onCreateAlbum, onSelectAlbum, onOpenSettings,
}: SidebarProps) {
  const [collapsed, setCollapsed] = useState(() => localStorage.getItem("lumina.sidebar") === "collapsed");
  const [albumsOpen, setAlbumsOpen] = useState(true);
  const [foldersOpen, setFoldersOpen] = useState(true);
  const navItems: { id: NavTab | "favorites"; label: string; icon: typeof Images; count?: number }[] = [
    { id: "photos", label: "All Photos", icon: Images, count: stats?.total_photos },
    { id: "favorites", label: "Favorites", icon: Heart, count: library.favorite_count },
    { id: "people", label: "People", icon: Users, count: stats?.total_people },
    { id: "trips", label: "Trips", icon: MapPin, count: stats?.total_trips },
    { id: "categories", label: "Categories", icon: Layers },
    { id: "duplicates", label: "Duplicates", icon: Copy },
  ];
  const current = activeTab !== "photos" ? activeTab : scope.favorite ? "favorites"
    : scope.person_id ? "people" : scope.trip_id ? "trips" : scope.category || scope.scene_cluster_id ? "categories"
    : scope.folder_id || scope.album_id ? null : "photos";

  function toggleSidebar() {
    localStorage.setItem("lumina.sidebar", collapsed ? "expanded" : "collapsed");
    setCollapsed(v => !v);
  }

  return <aside className={`library-rail${collapsed ? " collapsed" : ""}`} aria-label="Library navigation">
    <div className="rail-brand">
      {!collapsed && <><span className="brand-symbol"><Aperture size={22} strokeWidth={1.85}/></span>
        <span className="mr-auto">Lumina</span></>}
      <button type="button" className="icon-btn" title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
        onClick={toggleSidebar}>{collapsed ? <PanelLeftOpen size={17}/> : <PanelLeftClose size={17}/>}</button>
    </div>
    <div className="px-3.5 pb-2">
      <button className="primary-btn w-full" type="button" onClick={onAddFolder} title="Add Folder">
        <FolderPlus size={17}/>{!collapsed && "Add Folder"}
      </button>
    </div>
    <div className="min-h-0 flex-1 overflow-y-auto overflow-x-hidden px-3 pb-4">
      {!collapsed && <div className="rail-section">Library</div>}
      <nav aria-label="Library" className="space-y-0.5">
        {navItems.map(({ id, label, icon: Icon, count }) => (
          <button type="button" key={id} title={label} className="nav-item"
            aria-current={current === id ? "page" : undefined}
            onClick={() => id === "favorites" ? onSelectTab("photos", { favorite: true }) : onSelectTab(id)}>
            <Icon size={17} strokeWidth={1.8}/>
            {!collapsed && <><span>{label}</span>{count != null && <small>{count.toLocaleString()}</small>}</>}
          </button>
        ))}
      </nav>
      <div className="rail-section">
        {!collapsed && <button type="button" aria-expanded={albumsOpen} onClick={() => setAlbumsOpen(v => !v)}>
          Albums <ChevronDown size={13} className={albumsOpen ? "" : "-rotate-90"}/>
        </button>}
        <button type="button" title="New album" aria-label="New album" className="icon-btn" onClick={onCreateAlbum}>
          {collapsed ? <AlbumIcon size={17}/> : <Plus size={16}/>}
        </button>
      </div>
      {(albumsOpen || collapsed) && <div className="space-y-0.5">
        {!library.albums.length && !collapsed &&
          <button type="button" className="nav-item muted" onClick={onCreateAlbum}><AlbumIcon size={17}/>Create album</button>}
        {library.albums.map(a => <button key={a.id} type="button" className="nav-item"
          aria-current={scope.album_id === a.id ? "page" : undefined} title={a.name} onClick={() => onSelectAlbum(a)}>
          <AlbumCover album={a} baseUrl={baseUrl}/>
          {!collapsed && <><span className="truncate">{a.name}</span><small>{a.photo_count.toLocaleString()}</small></>}
        </button>)}
      </div>}
      {!collapsed && <>
        <div className="rail-section">
          <button type="button" aria-expanded={foldersOpen} onClick={() => setFoldersOpen(v => !v)}>
            Folders <ChevronDown size={13} className={foldersOpen ? "" : "-rotate-90"}/>
          </button>
          <button type="button" title="Add another folder" className="icon-btn" onClick={onAddFolder}><Plus size={16}/></button>
        </div>
        {foldersOpen && <div className="space-y-0.5">
          {!folders.length && <p className="px-3 py-1 text-xs leading-5 text-zinc-500">No folders added yet</p>}
          {folders.map(folder => (
            <div key={folder.id} className="rail-folder group" data-active={scope.folder_id === folder.id}>
              <button type="button" className="nav-item" aria-current={scope.folder_id === folder.id ? "page" : undefined}
                title={`${folder.path} · ${folder.status}`}
                onClick={() => onSelectTab("photos", { folder_id: folder.id, label: folderName(folder.path) })}>
                <Folder size={17} className={["offline", "error"].includes(folder.status) ? "text-amber-300" :
                  folder.status === "scanning" ? "animate-pulse text-indigo-300" : ""}/>
                <span className="truncate">{folderName(folder.path)}</span>
                <small>{folder.status === "offline" ? "Offline" : folder.photo_count.toLocaleString()}</small>
              </button>
              <div className="folder-actions">
                <button type="button" className="icon-btn" title="Rescan folder" onClick={() => onRescanFolder(folder.id)}><RefreshCw size={14}/></button>
                <button type="button" className="icon-btn" title="Verify file integrity" aria-label="Verify file integrity"
                  onClick={() => onVerifyFolder(folder)}><ShieldCheck size={15}/></button>
                <button type="button" className="icon-btn destructive" title="Remove folder from library" onClick={() => onDeleteFolder(folder)}><Trash2 size={14}/></button>
              </div>
            </div>
          ))}
        </div>}
      </>}
    </div>
    <div className="border-t border-white/[.07] p-3">
      <button className="nav-item" type="button" title="Settings & Hardware" onClick={onOpenSettings}>
        <Settings size={17}/>{!collapsed && <>
          <span>Settings &amp; Hardware</span>
          {health && <small title={health.device_name} className="hardware"><Cpu size={12}/>
            {health.hardware_pending ? "…" : health.gpu_available ? "GPU" : "CPU"}
          </small>}
        </>}
      </button>
    </div>
  </aside>;
}
