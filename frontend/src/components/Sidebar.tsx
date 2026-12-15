import {
  Copy,
  Cpu,
  FolderPlus,
  Images,
  Layers,
  MapPin,
  RefreshCw,
  Settings,
  Trash2,
  Users,
} from "lucide-react";
import type {
  FolderItem,
  HealthResponse,
  NavTab,
  StatsResponse,
} from "../api/types";

interface SidebarProps {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  stats: StatsResponse | null;
  health: HealthResponse | null;
  folders: FolderItem[];
  onAddFolder: () => void;
  onRescanFolder: (folderId: number) => void;
  onDeleteFolder: (folderId: number) => void;
  onSelectFolder: (folder: FolderItem) => void;
  activeFolderId?: number;
  onOpenSettings: () => void;
}

export function Sidebar({
  activeTab,
  onSelectTab,
  stats,
  health,
  folders,
  onAddFolder,
  onRescanFolder,
  onDeleteFolder,
  onSelectFolder,
  activeFolderId,
  onOpenSettings,
}: SidebarProps) {
  const navItems: {
    id: NavTab;
    label: string;
    icon: typeof Images;
    count?: number;
  }[] = [
    { id: "photos", label: "All Photos", icon: Images, count: stats?.total_photos },
    { id: "people", label: "People", icon: Users, count: stats?.total_people },
    { id: "trips", label: "Trips", icon: MapPin, count: stats?.total_trips },
    {
      id: "categories",
      label: "Categories",
      icon: Layers,
      count:
        stats != null ? stats.total_categories + stats.total_themes : undefined,
    },
    { id: "duplicates", label: "Duplicates", icon: Copy },
  ];

  return (
    <aside className="flex h-full w-64 shrink-0 flex-col border-r border-zinc-800/80 bg-zinc-900/60 select-none">
      <div className="flex items-center justify-between px-4 pt-5 pb-4">
        <div>
          <h1 className="text-base font-semibold tracking-tight text-white">
            Lumina Gallery
          </h1>
          <p className="text-[11px] text-zinc-500">Offline AI Library</p>
        </div>
        {health && (
          <span
            title={health.device_name}
            className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[10px] font-medium ${
              health.gpu_available
                ? "bg-emerald-500/15 text-emerald-300 ring-1 ring-emerald-500/30"
                : "bg-zinc-800 text-zinc-400"
            }`}
          >
            <Cpu className="h-3 w-3" />
            {health.gpu_available ? "GPU" : "CPU"}
          </span>
        )}
      </div>

      <div className="px-3 pb-3">
        <button
          type="button"
          onClick={onAddFolder}
          className="flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-3 py-2.5 text-sm font-medium text-white shadow-sm transition hover:bg-indigo-500 active:scale-[0.99] cursor-pointer"
        >
          <FolderPlus className="h-4 w-4" />
          Add Folder
        </button>
      </div>

      <nav className="space-y-1 px-3">
        {navItems.map((item) => {
          const Icon = item.icon;
          const isActive = activeTab === item.id && activeFolderId == null;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectTab(item.id)}
              className={`flex w-full items-center justify-between rounded-lg px-3 py-2 text-sm font-medium transition cursor-pointer ${
                isActive
                  ? "bg-indigo-500/15 text-indigo-300 ring-1 ring-indigo-500/30"
                  : "text-zinc-400 hover:bg-zinc-800/70 hover:text-zinc-100"
              }`}
            >
              <span className="flex items-center gap-2.5">
                <Icon className="h-4 w-4" />
                {item.label}
              </span>
              {item.count !== undefined && (
                <span className="rounded-md bg-zinc-800/80 px-1.5 py-0.5 text-[11px] tabular-nums text-zinc-400">
                  {item.count}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      <div className="mt-6 flex min-h-0 flex-1 flex-col border-t border-zinc-800/70 px-3 pt-4">
        <div className="mb-2 flex items-center justify-between px-1">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
            Folders ({folders.length})
          </span>
        </div>

        <div className="flex-1 space-y-1 overflow-y-auto pb-4">
          {folders.length === 0 ? (
            <p className="px-2 py-3 text-xs text-zinc-500">
              No folders indexed yet. Click Add Folder to begin.
            </p>
          ) : (
            folders.map((folder) => {
              const parts = folder.path.split(/[\\/]/).filter(Boolean);
              const shortName = parts[parts.length - 1] || folder.path;
              const isSelected = activeFolderId === folder.id;
              return (
                <div
                  key={folder.id}
                  className={`group flex items-center justify-between rounded-lg px-2.5 py-1.5 text-xs transition ${
                    isSelected
                      ? "bg-zinc-800 text-white"
                      : "text-zinc-400 hover:bg-zinc-800/60 hover:text-zinc-200"
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => onSelectFolder(folder)}
                    title={folder.path}
                    className="flex min-w-0 flex-1 items-center gap-2 text-left cursor-pointer"
                  >
                    <span
                      className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                        folder.status === "scanning"
                          ? "animate-pulse bg-amber-400"
                          : folder.status === "error"
                          ? "bg-rose-500"
                          : "bg-emerald-500/80"
                      }`}
                    />
                    <span className="truncate font-medium">{shortName}</span>
                    <span className="shrink-0 text-[10px] text-zinc-500 tabular-nums">
                      {folder.photo_count}
                    </span>
                  </button>

                  <div className="ml-1 flex shrink-0 items-center gap-0.5 opacity-0 transition group-hover:opacity-100">
                    <button
                      type="button"
                      title="Rescan folder"
                      onClick={() => onRescanFolder(folder.id)}
                      className="rounded p-1 text-zinc-400 hover:bg-zinc-700 hover:text-zinc-100 cursor-pointer"
                    >
                      <RefreshCw className="h-3 w-3" />
                    </button>
                    <button
                      type="button"
                      title="Remove folder from library"
                      onClick={() => onDeleteFolder(folder.id)}
                      className="rounded p-1 text-zinc-400 hover:bg-rose-500/20 hover:text-rose-300 cursor-pointer"
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  </div>
                </div>
              );
            })
          )}
        </div>
      </div>

      <div className="border-t border-zinc-800/80 p-3">
        <button
          type="button"
          onClick={onOpenSettings}
          className="flex w-full items-center gap-2 rounded-xl px-3 py-2 text-xs font-medium text-zinc-400 transition hover:bg-zinc-900 hover:text-zinc-100 cursor-pointer"
        >
          <Settings className="h-4 w-4" />
          Settings & Hardware
        </button>
      </div>
    </aside>
  );
}
