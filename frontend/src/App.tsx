import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AlertCircle, CheckCircle2, Undo2, X } from "lucide-react";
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
  SearchMode,
  StatsResponse,
  TripCluster,
} from "./api/types";
import { GalleryHeader } from "./components/GalleryHeader";
import { AlbumDialog, RemoveFolderDialog } from "./components/LibraryDialogs";
import { canGroupPhotos, favoriteOf, filterTags, readDensity } from "./components/libraryUtils";
import { useLibrary } from "./hooks/useLibrary";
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
import { isAbortError, resolveStageRefreshTargets, type RefreshSlices } from "./hooks/progressUtils";
import { useBackendStatus } from "./hooks/useBackendStatus";
import { useProgressSSE } from "./hooks/useProgressSSE";

interface LightboxState {
  photo: PhotoSummary;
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
  const [searchMode, setSearchMode] = useState<SearchMode>("description");
  const [density, setDensity] = useState(readDensity);
  const [refinements, setRefinements] = useState<PhotoFilter>({});
  const [similar, setSimilar] = useState<PhotoSummary | null>(null);
  const [similarFilters, setSimilarFilters] = useState<PhotoFilter>({});
  const [removeFolder, setRemoveFolder] = useState<FolderItem | null>(null);
  const [removing, setRemoving] = useState(false);
  const [comparing, setComparing] = useState(false);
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

  const activeFilters = similar ? similarFilters : refinements;
  const setFilters = similar ? setSimilarFilters : setRefinements;
  const query = !similar && searchMode === "description" ? searchQuery.trim() : "";
  const galleryFilter = useMemo<PhotoFilter>(() => {
    if (similar) return { similar_to: similar.id, ...similarFilters };
    const filename = searchMode === "filename" ? searchQuery.trim() : "";
    return { ...filter, ...refinements, ...(filename ? { filename } : {}) };
  }, [similar, similarFilters, filter, refinements, searchMode, searchQuery]);

  const clearSearch = useCallback(() => {
    setSearchInput("");
    setSearchQuery("");
    setRefinements({});
  }, []);

  const navigate = useCallback((tab: NavTab, scope: PhotoFilter = {}) => {
    setActiveTab(tab);
    setFilter(scope);
    clearSearch();
    setSimilar(null);
    setSimilarFilters({});
  }, [clearSearch]);

  // Keep the grid's page resolver stable until the viewer or comparison closes.
  const [gridRevision, setGridRevision] = useState(0);
  useEffect(() => {
    if (!lightbox && !comparing) setGridRevision(refreshKey);
  }, [lightbox, comparing, refreshKey]);

  const organizer = useLibrary(baseUrl, isReady, refreshKey, target => {
    if (target === "favorites" ? galleryFilter.favorite : galleryFilter.unfiled || galleryFilter.album_id === target.id) {
      setRefreshKey(v => v + 1);
    }
  }, albumId => navigate("photos", albumId == null ? {} : { album_id: albumId }));
  const album = organizer.library.albums.find(a => a.id === filter.album_id);

  // Debounce search input
  useEffect(() => {
    if (!searchInput.trim()) { setSearchQuery(""); return; }
    const t = window.setTimeout(() => setSearchQuery(searchInput), 280);
    return () => window.clearTimeout(t);
  }, [searchInput]);

  const refreshAbortRef = useRef<AbortController | null>(null);
  const lastStageRef = useRef<string | undefined>(undefined);

  const applyPeopleUpdate = useCallback((ppl: PeopleListResponse) => {
    setPeopleData(ppl);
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
    const validPersonIds = new Set(ppl.items.map((p) => p.id));
    setRefinements((prev) => {
      if (prev.person_id == null || validPersonIds.has(prev.person_id)) return prev;
      const { person_id: _pid, ...rest } = prev;
      return rest;
    });
    setSimilarFilters((prev) => {
      if (prev.person_id == null || validPersonIds.has(prev.person_id)) return prev;
      const { person_id: _pid, ...rest } = prev;
      return rest;
    });
  }, []);

  const refreshSlices = useCallback(
    async (slices: RefreshSlices) => {
      if (!baseUrl || !isReady) return;
      refreshAbortRef.current?.abort();
      const controller = new AbortController();
      refreshAbortRef.current = controller;
      const { signal } = controller;
      const needsClusters = Boolean(slices.people || slices.trips || slices.categories);
      if (needsClusters) setClustersLoading(true);
      try {
        const [s, fl, ppl, tr, cat] = await Promise.all([
          slices.stats ? fetchStats(baseUrl, signal) : Promise.resolve(null),
          slices.folders ? fetchFolders(baseUrl, signal) : Promise.resolve(null),
          slices.people ? fetchPeople(baseUrl, signal) : Promise.resolve(null),
          slices.trips ? fetchTrips(baseUrl, signal) : Promise.resolve(null),
          slices.categories ? fetchCategories(baseUrl, signal) : Promise.resolve(null),
        ]);
        if (signal.aborted) return;
        if (s !== null) setStats(s);
        if (fl !== null) setFolders(fl);
        if (ppl !== null) applyPeopleUpdate(ppl);
        if (tr !== null) setTrips(tr);
        if (cat !== null) setCategories(cat);
        if (slices.grid) setRefreshKey((k) => k + 1);
      } catch (err) {
        if (signal.aborted || isAbortError(err)) return;
        setToastError(err instanceof Error ? err.message : "Failed to refresh gallery");
      } finally {
        if (needsClusters && refreshAbortRef.current === controller) {
          setClustersLoading(false);
        }
      }
    },
    [baseUrl, isReady, applyPeopleUpdate]
  );

  const refreshAll = useCallback(
    (refreshGrid = true) =>
      refreshSlices({
        stats: true,
        folders: true,
        people: true,
        trips: true,
        categories: true,
        grid: refreshGrid,
      }),
    [refreshSlices]
  );

  useEffect(() => {
    if (isReady) {
      // PhotoGrid and useLibrary already request their own initial pages.
      void refreshAll(false);
    }
    return () => {
      refreshAbortRef.current?.abort();
    };
  }, [isReady, refreshAll]);

  const progress = useProgressSSE(baseUrl, isReady, refreshAll);
  useEffect(() => {
    const stage = progress?.stage;
    const targets = resolveStageRefreshTargets(stage, lastStageRef.current);
    lastStageRef.current = stage;
    if (targets) {
      void refreshSlices(targets);
    }
  }, [progress?.stage, refreshSlices]);
  const canGroup = canGroupPhotos(galleryFilter, query);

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
        setRemoving(true);
        await deleteFolder(baseUrl, folderId);
        if (filter.folder_id === folderId) navigate("photos");
        await refreshAll();
      } catch (err) {
        setToastError(err instanceof Error ? err.message : "Failed to remove folder");
      } finally {
        setRemoving(false);
        setRemoveFolder(null);
      }
    },
    [baseUrl, filter.folder_id, refreshAll, navigate]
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
          setLightbox(prev => prev === lightbox ? { ...prev, photo: nextPhoto, index: nextIndex } : prev);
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

  const titles: Record<NavTab, string> = {
    photos: similar ? "Similar photos" : album?.name || (filter.favorite ? "Favorites" : filter.label || "All Photos"),
    people: "People", trips: "Trips & Locations", duplicates: "Near-Duplicates", categories: "Categories & Themes",
  };
  const title = titles[activeTab];
  const favorite = lightbox ? favoriteOf(lightbox.photo, organizer.overrides) : false;
  const blocked = !!(settingsOpen || lightbox || comparing || removeFolder || organizer.dialog);

  return (
    <div className="lumina-shell flex h-full w-full text-zinc-100">
      <Sidebar baseUrl={baseUrl} activeTab={activeTab} scope={filter} onSelectTab={navigate}
        stats={stats} health={health} library={organizer.library} folders={folders}
        onAddFolder={() => void handleAddFolder()} onRescanFolder={id => void handleRescanFolder(id)}
        onDeleteFolder={setRemoveFolder} onCreateAlbum={() => organizer.showDialog({ action: "create", ids: [] })}
        onSelectAlbum={a => navigate("photos", { album_id: a.id })} onOpenSettings={() => setSettingsOpen(true)}/>

      <div className="flex min-w-0 flex-1 flex-col">
        {activeTab === "photos"
          ? <GalleryHeader title={title} baseUrl={baseUrl} scope={filter} album={similar ? undefined : album}
              people={peopleData.items} similar={similar} query={searchInput} onQuery={setSearchInput} mode={searchMode} setMode={setSearchMode}
              filters={activeFilters} setFilters={setFilters} blocked={blocked}
              onBack={() => {
                if (similar) { setSimilar(null); setSimilarFilters({}); }
                else navigate(filter.person_id ? "people" : filter.trip_id ? "trips" :
                  filter.category || filter.scene_cluster_id ? "categories" : "photos");
              }}
              onEdit={a => organizer.showDialog({ action: "rename", album: a })}
              onDelete={a => organizer.showDialog({ action: "delete", album: a })}/>
          : <header className="gallery-heading section-heading"><h1>{title}</h1></header>}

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
              controls={{
                canGroup, grouped: grouped && canGroup, sort, density,
                onToggleSort: () => setSort(s => s === "date_desc" ? "date_asc" : "date_desc"),
                setDensity: next => { localStorage.setItem("lumina.density", next); setDensity(next); },
                onToggleGroup: () => {
                  localStorage.setItem("groupPhotos", grouped ? "off" : "on");
                  setGrouped(!grouped);
                },
              }}
              actions={{
                busy: organizer.busy, favoriteOverrides: organizer.overrides,
                onFavorite: (ids, present) => organizer.change("favorites", ids, present),
                onAddToAlbum: (ids, done) => organizer.showDialog({ action: "add", ids, onDone: done }),
                onRemoveFromAlbum: album && !similar ? ids => organizer.change(album, ids, false) : undefined,
                onSimilar: photo => { setSimilar(photo); setSimilarFilters({}); },
              }}
              comparing={comparing} setComparing={setComparing}
              refined={!!(filterTags(activeFilters, peopleData.items).length || (!similar && searchQuery.trim()))}
              onClear={() => similar ? setSimilarFilters({}) : clearSearch()}
              onLibrary={() => navigate("photos")}
              onChange={() => setRefreshKey(k => k + 1)}
              baseUrl={baseUrl}
              filter={galleryFilter}
              search={query}
              refreshKey={gridRevision}
              onAddFolder={() => void handleAddFolder()}
              onSelectPhoto={(photo, index, total, resolveAt) =>
                setLightbox({
                  photo,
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
                navigate("photos", { person_id: person.id, label: person.name });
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
              favoriteOverrides={organizer.overrides}
              busy={organizer.busy}
              onFavorite={(ids, present) => organizer.change("favorites", ids, present)}
              onSelectPhoto={(photo, index, total, resolveAt) =>
                setLightbox({
                  photo,
                  index,
                  total,
                  resolveAt,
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
                navigate("photos", { trip_id: trip.id, label: trip.name });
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
                navigate("photos", { category: cat.name, label: cat.name });
              }}
              onSelectTheme={(theme) => {
                navigate("photos", { scene_cluster_id: theme.id, label: theme.label });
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
          photoId={lightbox.photo.id}
          favorite={favorite}
          favoriteBusy={organizer.busy}
          onAddToAlbum={() => organizer.showDialog({ action: "add", ids: [lightbox.photo.id] })}
          onSimilar={() => {
            if (activeTab !== "photos") navigate("photos");
            setSimilar(lightbox.photo);
            setSimilarFilters({});
            setLightbox(null);
          }}
          onToggleFavorite={id => void organizer.change("favorites", [id], !favorite)}
          index={lightbox.index}
          total={lightbox.total}
          refreshKey={refreshKey}
          onClose={() => setLightbox(null)}
          onNavigate={(delta) => void handleLightboxNavigate(delta)}
          onApplyFilter={(nextFilter, tab) => navigate(tab || "photos", nextFilter)}
          onPeopleChanged={() => void refreshAll()}
        />
      )}

      {organizer.dialog && <AlbumDialog baseUrl={baseUrl} state={organizer.dialog} busy={organizer.busy}
        error={organizer.dialogError} albums={organizer.library.albums} onClose={() => organizer.showDialog(null)}
        onSubmit={organizer.submit}/>}
      {removeFolder && <RemoveFolderDialog folder={removeFolder} busy={removing} onClose={() => setRemoveFolder(null)}
        onConfirm={() => void handleDeleteFolder(removeFolder.id)}/>}
      {organizer.notice && <div role={organizer.notice.error ? "alert" : "status"} className="library-toast">
        {organizer.notice.error ? <AlertCircle size={17} className="shrink-0 text-rose-300"/> :
          <CheckCircle2 size={17} className="shrink-0 text-emerald-300"/>}
        <span className="truncate">{organizer.notice.message}</span>
        {organizer.undo && <button type="button" className="text-btn" disabled={organizer.busy} onClick={organizer.undo}>
          <Undo2 size={15}/>Undo
        </button>}
        <button type="button" title="Dismiss message" className="icon-btn" onClick={() => organizer.setNotice(null)}><X size={15}/></button>
      </div>}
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
