import { useCallback, useEffect, useRef, useState } from "react";
import { ArrowLeft, ArrowUpDown, Layers, Search, X } from "lucide-react";
import {
  addFolder,
  deleteFolder,
  fetchCategories,
  fetchFolders,
  fetchHealth,
  fetchPeople,
  fetchStats,
  fetchTrips,
  pickFolderNative,
  renamePerson,
  renameTrip,
  rescanFolder,
} from "./api/client";
import type {
  CategoriesResponse,
  FolderItem,
  NavTab,
  PeopleListResponse,
  PhotoFilter,
  PhotoSummary,
  StatsResponse,
  TripCluster,
} from "./api/types";
import { CategoriesView } from "./components/CategoriesView";
import { DuplicatesView } from "./components/DuplicatesView";
import { LightboxModal } from "./components/LightboxModal";
import { PeopleView } from "./components/PeopleView";
import { PhotoGrid } from "./components/PhotoGrid";
import { ProgressBar } from "./components/ProgressBar";
import { SettingsModal } from "./components/SettingsModal";
import { Sidebar } from "./components/Sidebar";
import { SplashScreen } from "./components/SplashScreen";
import { TripsView } from "./components/TripsView";
import { useBackendStatus } from "./hooks/useBackendStatus";
import { useProgressSSE } from "./hooks/useProgressSSE";

interface LightboxState {
  photoId: number;
  index: number;
  total: number;
  resolveAt: (index: number) => Promise<PhotoSummary | null>;
}

export function App() {
  const { baseUrl, health, isReady, attempts, setHealth, phase, error, timedOut } = useBackendStatus();
  useEffect(() => {
    if (!baseUrl || !health?.hardware_pending) return;
    let active = true;
    const timer = window.setInterval(async () => {
      try {
        const result = await fetchHealth(baseUrl);
        if (active && !result.hardware_pending) setHealth(result);
      } catch {
        // Leave the gallery usable while the local hardware probe initializes.
      }
    }, 1500);
    return () => { active = false; window.clearInterval(timer); };
  }, [baseUrl, health?.hardware_pending, setHealth]);

  const [activeTab, setActiveTab] = useState<NavTab>("photos");
  const [filter, setFilter] = useState<PhotoFilter>({});
  const [sort, setSort] = useState<"date_desc" | "date_asc">("date_desc");
  const [searchInput, setSearchInput] = useState("");
  const [searchQuery, setSearchQuery] = useState("");
  const [refreshKey, setRefreshKey] = useState(0);
  const [grouped, setGrouped] = useState(() => localStorage.getItem("groupPhotos") !== "off");
  const [settingsOpen, setSettingsOpen] = useState(false);

  const [stats, setStats] = useState<StatsResponse | null>(null);
  const [folders, setFolders] = useState<FolderItem[]>([]);
  const [peopleData, setPeopleData] = useState<PeopleListResponse>({
    items: [],
    unassigned_faces: 0,
  });
  const [trips, setTrips] = useState<TripCluster[]>([]);
  const [categories, setCategories] = useState<CategoriesResponse | null>(null);
  const [clustersLoading, setClustersLoading] = useState(false);
  const [toastError, setToastError] = useState<string | null>(null);
  const [lightbox, setLightbox] = useState<LightboxState | null>(null);

  // Debounce search input
  useEffect(() => {
    const t = window.setTimeout(() => setSearchQuery(searchInput), 220);
    return () => window.clearTimeout(t);
  }, [searchInput]);

  const refreshAll = useCallback(async () => {
    if (!baseUrl || !isReady) return;
    setClustersLoading(true);
    try {
      const [s, fl, ppl, tr, cat] = await Promise.all([
        fetchStats(baseUrl),
        fetchFolders(baseUrl),
        fetchPeople(baseUrl),
        fetchTrips(baseUrl),
        fetchCategories(baseUrl),
      ]);
      setStats(s);
      setFolders(fl);
      setPeopleData(ppl);
      setTrips(tr);
      setCategories(cat);
      setFilter((prev) => {
        if (prev.person_id == null) return prev;
        const matched = ppl.items.find((p) => p.id === prev.person_id);
        if (!matched) {
          const { person_id: _pid, label: _lbl, ...rest } = prev;
          return rest;
        }
        if (matched.name !== prev.label) {
          return { ...prev, label: matched.name };
        }
        return prev;
      });
      setRefreshKey((k) => k + 1);
    } catch (err) {
      setToastError(err instanceof Error ? err.message : "Failed to refresh gallery");
    } finally {
      setClustersLoading(false);
    }
  }, [baseUrl, isReady]);

  useEffect(() => {
    if (isReady) {
      void refreshAll();
    }
  }, [isReady, refreshAll]);

  const progress = useProgressSSE(baseUrl, isReady, refreshAll);
  useEffect(() => {
    if (["grouping", "faces", "error"].includes(progress?.stage ?? "")) void refreshAll();
  }, [progress?.stage, refreshAll]);
  const canGroup = !searchQuery.trim() && !filter.date_from && !filter.date_to &&
    filter.person_id == null && filter.trip_id == null && !filter.category && filter.scene_cluster_id == null;

  // Clear toast automatically
  useEffect(() => {
    if (!toastError) return;
    const t = window.setTimeout(() => setToastError(null), 5000);
    return () => window.clearTimeout(t);
  }, [toastError]);

  const handleAddFolder = useCallback(async () => {
    if (!baseUrl) return;
    try {
      const picked = await pickFolderNative();
      if (!picked) return;
      await addFolder(baseUrl, picked, true);
      const fl = await fetchFolders(baseUrl);
      setFolders(fl);
    } catch (err) {
      setToastError(err instanceof Error ? err.message : "Failed to add folder");
    }
  }, [baseUrl]);

  const handleRescanFolder = useCallback(
    async (folderId: number) => {
      if (!baseUrl) return;
      try {
        await rescanFolder(baseUrl, folderId);
        const fl = await fetchFolders(baseUrl);
        setFolders(fl);
      } catch (err) {
        setToastError(err instanceof Error ? err.message : "Failed to rescan folder");
      }
    },
    [baseUrl]
  );

  const handleDeleteFolder = useCallback(
    async (folderId: number) => {
      if (!baseUrl) return;
      try {
        await deleteFolder(baseUrl, folderId);
        if (filter.folder_id === folderId) {
          setFilter({});
        }
        await refreshAll();
      } catch (err) {
        setToastError(err instanceof Error ? err.message : "Failed to remove folder");
      }
    },
    [baseUrl, filter.folder_id, refreshAll]
  );

  const handleRenamePerson = useCallback(
    async (personId: number, name: string) => {
      if (!baseUrl) return;
      const updated = await renamePerson(baseUrl, personId, name);
      setPeopleData((prev) => ({
        ...prev,
        items: prev.items.map((p) => (p.id === personId ? updated : p)),
      }));
    },
    [baseUrl]
  );

  const handleRenameTrip = useCallback(
    async (tripId: number, name: string) => {
      if (!baseUrl) return;
      const updated = await renameTrip(baseUrl, tripId, name);
      setTrips((prev) => prev.map((t) => (t.id === tripId ? updated : t)));
    },
    [baseUrl]
  );

  const lightboxNavLock = useRef(false);
  const handleLightboxNavigate = useCallback(
    async (delta: number) => {
      if (!lightbox || lightboxNavLock.current) return;
      const nextIndex = lightbox.index + delta;
      if (nextIndex < 0 || nextIndex >= lightbox.total) return;
      lightboxNavLock.current = true;
      try {
        const nextPhoto = await lightbox.resolveAt(nextIndex);
        if (nextPhoto) {
          setLightbox((prev) =>
            prev
              ? {
                  ...prev,
                  photoId: nextPhoto.id,
                  index: nextIndex,
                }
              : null
          );
        }
      } finally {
        lightboxNavLock.current = false;
      }
    },
    [lightbox]
  );

  if (!isReady || !baseUrl) {
    return <SplashScreen attempts={attempts} baseUrl={baseUrl} phase={phase} error={error} timedOut={timedOut} />;
  }

  const hasSubFilter =
    filter.folder_id != null ||
    filter.person_id != null ||
    filter.trip_id != null ||
    Boolean(filter.category) ||
    filter.scene_cluster_id != null ||
    Boolean(filter.date_from) ||
    Boolean(filter.date_to);

  const headerTitle = hasSubFilter
    ? filter.label || "Filtered Photos"
    : activeTab === "photos"
    ? "All Photos"
    : activeTab === "people"
    ? "People"
    : activeTab === "trips"
    ? "Trips & Locations"
    : activeTab === "duplicates"
    ? "Near-Duplicates"
    : "Categories & Themes";

  return (
    <div className="flex h-full w-full bg-zinc-950 text-zinc-100">
      <Sidebar
        activeTab={activeTab}
        onSelectTab={(tab) => {
          setActiveTab(tab);
          setFilter({});
        }}
        stats={stats}
        health={health}
        folders={folders}
        onAddFolder={() => void handleAddFolder()}
        onRescanFolder={(id) => void handleRescanFolder(id)}
        onDeleteFolder={(id) => void handleDeleteFolder(id)}
        onSelectFolder={(folder) => {
          setActiveTab("photos");
          setFilter({
            folder_id: folder.id,
            label: folder.path.split(/[\\/]/).filter(Boolean).pop() || folder.path,
          });
        }}
        activeFolderId={filter.folder_id}
        onOpenSettings={() => setSettingsOpen(true)}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        {/* Top bar */}
        <header className="flex min-h-14 shrink-0 flex-wrap items-center justify-between gap-2 border-b border-zinc-800/80 bg-zinc-950/80 px-6 py-2 backdrop-blur">
          <div className="flex min-w-0 items-center gap-3">
            {hasSubFilter && (
              <button
                type="button"
                onClick={() => setFilter({})}
                className="inline-flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-900 px-2.5 py-1 text-xs text-zinc-300 hover:bg-zinc-800 hover:text-white cursor-pointer"
              >
                <ArrowLeft className="h-3.5 w-3.5" />
                Clear
              </button>
            )}
            <h2 className="truncate text-base font-semibold tracking-tight text-white">
              {headerTitle}
            </h2>
          </div>

          {activeTab === "photos" && (
            <div className="flex flex-wrap items-center gap-2">
              <div className="hidden 2xl:flex items-center gap-1 rounded-lg border border-zinc-800/80 bg-zinc-900/60 p-0.5 text-[11px]">
                {(["people", "trips", "categories", "duplicates"] as const).map((tab) => (
                  <button
                    key={tab}
                    type="button"
                    onClick={() => setActiveTab(tab)}
                    className="rounded-md px-2 py-1 capitalize text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100 cursor-pointer"
                  >
                    {tab}
                  </button>
                ))}
              </div>

              <button type="button" disabled={!canGroup} aria-pressed={canGroup && grouped}
                title={canGroup ? "Group similar photos" : "Clear search and filters to group photos"}
                className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 px-3 py-1.5 text-xs text-zinc-300 aria-pressed:bg-indigo-500/20 aria-pressed:text-indigo-200 aria-pressed:border-indigo-400/50 disabled:opacity-40 cursor-pointer"
                onClick={() => {
                  localStorage.setItem("groupPhotos", grouped ? "off" : "on");
                  setGrouped(!grouped);
                }}>
                <Layers size={15} /> {canGroup && grouped ? "Grouped" : "Group similar"}
              </button>
              <input
                type="date"
                title="From date"
                value={filter.date_from ?? ""}
                onChange={(e) =>
                  setFilter((f) => ({ ...f, date_from: e.target.value || undefined }))
                }
                className="rounded-lg border border-zinc-800 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-300 focus:border-indigo-500/60 focus:outline-none"
              />
              <input
                type="date"
                title="To date"
                value={filter.date_to ?? ""}
                onChange={(e) =>
                  setFilter((f) => ({ ...f, date_to: e.target.value || undefined }))
                }
                className="rounded-lg border border-zinc-800 bg-zinc-900 px-2 py-1 text-[11px] text-zinc-300 focus:border-indigo-500/60 focus:outline-none"
              />

              <div className="relative">
                <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-zinc-500" />
                <input
                  type="text"
                  value={searchInput}
                  onChange={(e) => setSearchInput(e.target.value)}
                  placeholder="Semantic search..."
                  className="w-48 rounded-lg border border-zinc-800 bg-zinc-900 py-1.5 pr-7 pl-8 text-xs text-zinc-100 placeholder:text-zinc-500 focus:border-indigo-500/60 focus:outline-none"
                />
                {searchInput && (
                  <button
                    type="button"
                    onClick={() => setSearchInput("")}
                    className="absolute top-1/2 right-2 -translate-y-1/2 text-zinc-500 hover:text-zinc-200 cursor-pointer"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>

              <button
                type="button"
                onClick={() =>
                  setSort((s) => (s === "date_desc" ? "date_asc" : "date_desc"))
                }
                className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-800 bg-zinc-900 px-2.5 py-1.5 text-xs text-zinc-300 hover:bg-zinc-800 hover:text-white cursor-pointer"
              >
                <ArrowUpDown className="h-3.5 w-3.5 text-zinc-400" />
                {sort === "date_desc" ? "Newest" : "Oldest"}
              </button>
            </div>
          )}
        </header>

        {toastError && (
          <div className="flex items-center justify-between bg-rose-500/15 px-6 py-2 text-xs text-rose-200 border-b border-rose-500/30">
            <span>{toastError}</span>
            <button
              type="button"
              onClick={() => setToastError(null)}
              className="rounded p-0.5 hover:bg-rose-500/20 cursor-pointer"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}

        {/* Active View */}
        <main className="min-h-0 flex-1">
          {activeTab === "photos" && (
            <PhotoGrid
              grouped={grouped && canGroup}
              onChange={() => setRefreshKey(k => k + 1)}
              baseUrl={baseUrl}
              filter={filter}
              sort={sort}
              search={searchQuery}
              refreshKey={refreshKey}
              onAddFolder={() => void handleAddFolder()}
              onSelectPhoto={(photo, index, total, resolveAt) =>
                setLightbox({
                  photoId: photo.id,
                  index,
                  total,
                  resolveAt,
                })
              }
            />
          )}

          {activeTab === "people" && (
            <PeopleView
              baseUrl={baseUrl}
              people={peopleData.items}
              unassignedFaces={peopleData.unassigned_faces}
              membershipVersion={peopleData.membership_version}
              canUndoMerge={Boolean(peopleData.can_undo_merge)}
              latestMerge={peopleData.latest_merge ?? null}
              canUndoAssignment={Boolean(peopleData.can_undo_assignment)}
              latestAssignment={peopleData.latest_assignment ?? null}
              unresolvedDecisions={peopleData.unresolved_decisions ?? 0}
              loading={clustersLoading}
              onSelectPerson={(person) => {
                setActiveTab("photos");
                setFilter({ person_id: person.id, label: person.name });
              }}
              onRenamePerson={handleRenamePerson}
              refreshKey={refreshKey}
              onPeopleChanged={() => void refreshAll()}
            />
          )}

          {activeTab === "duplicates" && (
            <DuplicatesView
              baseUrl={baseUrl}
              refreshKey={refreshKey}
              onSelectPhoto={(photo) =>
                setLightbox({
                  photoId: photo.id,
                  index: 0,
                  total: 1,
                  resolveAt: async () => photo,
                })
              }
            />
          )}

          {activeTab === "trips" && (
            <TripsView
              baseUrl={baseUrl}
              trips={trips}
              loading={clustersLoading}
              onSelectTrip={(trip) => {
                setActiveTab("photos");
                setFilter({ trip_id: trip.id, label: trip.name });
              }}
              onRenameTrip={handleRenameTrip}
            />
          )}

          {activeTab === "categories" && (
            <CategoriesView
              baseUrl={baseUrl}
              categories={categories}
              loading={clustersLoading}
              onSelectCategory={(cat) => {
                setActiveTab("photos");
                setFilter({ category: cat.name, label: cat.name });
              }}
              onSelectTheme={(theme) => {
                setActiveTab("photos");
                setFilter({ scene_cluster_id: theme.id, label: theme.label });
              }}
            />
          )}
        </main>

        {/* Bottom Progress Bar */}
        <ProgressBar progress={progress} />
      </div>

      {lightbox && (
        <LightboxModal
          baseUrl={baseUrl}
          photoId={lightbox.photoId}
          index={lightbox.index}
          total={lightbox.total}
          refreshKey={refreshKey}
          onClose={() => setLightbox(null)}
          onNavigate={(delta) => void handleLightboxNavigate(delta)}
          onApplyFilter={(nextFilter, tab) => {
            if (tab) setActiveTab(tab);
            setFilter(nextFilter);
          }}
          onPeopleChanged={() => void refreshAll()}
        />
      )}

      {settingsOpen && (
        <SettingsModal
          baseUrl={baseUrl}
          health={health}
            onHealthChange={setHealth}
          onClose={() => setSettingsOpen(false)}
          onJobStarted={() => setRefreshKey((k) => k + 1)}
        />
      )}
    </div>
  );
}
export default App;
