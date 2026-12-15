import { useEffect, useState } from "react";
import { CopyCheck, Loader2 } from "lucide-react";
import { fetchDuplicates } from "../api/client";
import type { DuplicateGroup, PhotoSummary } from "../api/types";

interface DuplicatesViewProps {
  baseUrl: string;
  refreshKey: number;
  onSelectPhoto: (photo: PhotoSummary) => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function DuplicatesView({
  baseUrl,
  refreshKey,
  onSelectPhoto,
}: DuplicatesViewProps) {
  const [groups, setGroups] = useState<DuplicateGroup[]>([]);
  const [totalDupPhotos, setTotalDupPhotos] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    void fetchDuplicates(baseUrl)
      .then((res) => {
        if (cancelled) return;
        setGroups(res.groups);
        setTotalDupPhotos(res.total_duplicate_photos);
      })
      .catch((err) => {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : "Failed to load duplicates");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [baseUrl, refreshKey]);

  if (loading) {
    return (
      <div className="flex h-full items-center justify-center">
        <Loader2 className="h-6 w-6 animate-spin text-indigo-400" />
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex h-full items-center justify-center p-6 text-sm text-rose-400">
        {error}
      </div>
    );
  }

  if (groups.length === 0) {
    return (
      <div className="flex h-full flex-col items-center justify-center px-6 text-center">
        <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl bg-zinc-900 ring-1 ring-zinc-800">
          <CopyCheck className="h-6 w-6 text-emerald-400" />
        </div>
        <p className="text-sm font-medium text-zinc-200">No near-duplicate photos found</p>
        <p className="mt-1 max-w-sm text-xs text-zinc-500">
          Photos with high perceptual hash and CLIP similarity will appear here for read-only inspection.
        </p>
      </div>
    );
  }

  return (
    <div className="h-full overflow-y-auto px-6 py-5">
      <div className="mb-5 flex items-center justify-between">
        <div>
          <h2 className="text-sm font-semibold text-zinc-100">
            Near-Duplicate Groups ({groups.length})
          </h2>
          <p className="text-xs text-zinc-500">
            {totalDupPhotos} photos across {groups.length} groups · Read-only inspection
          </p>
        </div>
      </div>

      <div className="space-y-4">
        {groups.map((group) => (
          <div
            key={group.group_id}
            className="rounded-2xl border border-zinc-800/80 bg-zinc-900/50 p-4"
          >
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-medium text-zinc-200">
                Group #{group.group_id} · {group.photos.length} photos
              </span>
              <div className="flex items-center gap-3 text-zinc-400">
                <span>CLIP {(group.max_clip_similarity * 100).toFixed(1)}%</span>
                <span>pHash Δ {group.min_hamming_distance}</span>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5">
              {group.photos.map((photo) => (
                <button
                  key={photo.id}
                  type="button"
                  onClick={() =>
                    onSelectPhoto({
                      id: photo.id,
                      folder_id: photo.folder_id,
                      file_name: photo.file_name,
                      width: photo.width,
                      height: photo.height,
                      taken_at: photo.effective_at,
                      effective_at: photo.effective_at,
                      gps_lat: null,
                      gps_lon: null,
                      trip_cluster_id: null,
                      scene_cluster_id: null,
                      scene_category: null,
                      thumbnail_url: photo.thumbnail_url,
                    })
                  }
                  className="group overflow-hidden rounded-xl border border-zinc-800/80 bg-zinc-950/70 text-left transition hover:border-indigo-400/60 cursor-pointer"
                >
                  <div className="aspect-square w-full overflow-hidden bg-zinc-900">
                    <img
                      src={`${baseUrl}${photo.thumbnail_url}`}
                      alt={photo.file_name}
                      loading="lazy"
                      className="h-full w-full object-cover transition duration-300 group-hover:scale-[1.03]"
                    />
                  </div>
                  <div className="p-2">
                    <p className="truncate text-[11px] font-medium text-zinc-200">
                      {photo.file_name}
                    </p>
                    <p className="mt-0.5 text-[10px] text-zinc-500">
                      {photo.width && photo.height ? `${photo.width}×${photo.height} · ` : ""}
                      {formatBytes(photo.file_size)}
                    </p>
                  </div>
                </button>
              ))}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
