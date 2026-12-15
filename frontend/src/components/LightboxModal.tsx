import { useEffect, useState } from "react";
import {
  Camera,
  ChevronLeft,
  ChevronRight,
  Eye,
  EyeOff,
  Info,
  Layers,
  MapPin,
  RotateCcw,
  Sparkles,
  Trash2,
  User,
  UserCheck,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { fetchPhotoDetail, removePersonFace, setPersonAvatar } from "../api/client";
import type { PhotoDetail, PhotoFilter } from "../api/types";

interface LightboxModalProps {
  baseUrl: string;
  photoId: number;
  index: number;
  total: number;
  refreshKey?: number;
  onClose: () => void;
  onNavigate: (delta: number) => void;
  onApplyFilter: (filter: PhotoFilter, targetTab?: "photos") => void;
  onPeopleChanged?: () => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function LightboxModal({
  baseUrl,
  photoId,
  index,
  total,
  refreshKey = 0,
  onClose,
  onNavigate,
  onApplyFilter,
  onPeopleChanged,
}: LightboxModalProps) {
  const [detail, setDetail] = useState<PhotoDetail | null>(null);
  const [showExif, setShowExif] = useState(true);
  const [showFaces, setShowFaces] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [zoom, setZoom] = useState(1);

  useEffect(() => {
    setZoom(1);
    setDetail(null);
  }, [photoId]);

  useEffect(() => {
    let cancelled = false;
    setError(null);
    fetchPhotoDetail(baseUrl, photoId)
      .then((res) => {
        if (!cancelled) setDetail(res);
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : "Could not load metadata");
      });
    return () => {
      cancelled = true;
    };
  }, [baseUrl, photoId, refreshKey]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
      else if (e.key === "ArrowLeft" && index > 0) onNavigate(-1);
      else if (e.key === "ArrowRight" && index < total - 1) onNavigate(1);
      else if (e.key.toLowerCase() === "i") setShowExif((v) => !v);
      else if (e.key.toLowerCase() === "f") setShowFaces((v) => !v);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onClose, onNavigate, index, total]);

  return (
    <div className="fixed inset-0 z-50 flex bg-black/92 backdrop-blur-md">
      {/* Main image stage */}
      <div className="relative flex flex-1 flex-col overflow-hidden">
        {/* Top bar */}
        <div className="flex items-center justify-between px-5 py-3 text-xs text-zinc-300">
          <div className="min-w-0">
            <span className="truncate font-medium text-white">
              {detail?.file_name ?? (error ? "Photo" : "Loading...")}
            </span>
            <span className="ml-3 text-zinc-500 tabular-nums">
              {index + 1} / {total}
            </span>
          </div>

          <div className="flex items-center gap-2">
            <div className="flex items-center gap-1 rounded-lg bg-zinc-900 px-1.5 py-1">
              <button
                type="button"
                title="Zoom out"
                onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))))}
                className="rounded p-1 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200 cursor-pointer"
              >
                <ZoomOut className="h-3.5 w-3.5" />
              </button>
              <span className="min-w-[3rem] text-center text-[11px] tabular-nums text-zinc-300">
                {Math.round(zoom * 100)}%
              </span>
              <button
                type="button"
                title="Zoom in"
                onClick={() => setZoom((z) => Math.min(4, Number((z + 0.25).toFixed(2))))}
                className="rounded p-1 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200 cursor-pointer"
              >
                <ZoomIn className="h-3.5 w-3.5" />
              </button>
              {zoom !== 1 && (
                <button
                  type="button"
                  title="Reset zoom"
                  onClick={() => setZoom(1)}
                  className="rounded p-1 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-200 cursor-pointer"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
            {detail && detail.faces.length > 0 && (
              <button
                type="button"
                onClick={() => setShowFaces((v) => !v)}
                className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs transition cursor-pointer ${
                  showFaces
                    ? "bg-indigo-500/20 text-indigo-300 ring-1 ring-indigo-500/40"
                    : "bg-zinc-900 text-zinc-400 hover:text-zinc-200"
                }`}
              >
                {showFaces ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
                Faces ({detail.faces.length})
              </button>
            )}
            <button
              type="button"
              onClick={() => setShowExif((v) => !v)}
              className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs transition cursor-pointer ${
                showExif
                  ? "bg-zinc-800 text-white"
                  : "bg-zinc-900 text-zinc-400 hover:text-zinc-200"
              }`}
            >
              <Info className="h-3.5 w-3.5" />
              EXIF
            </button>
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg bg-zinc-900 p-1.5 text-zinc-300 hover:bg-zinc-800 hover:text-white cursor-pointer"
              aria-label="Close lightbox"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {error && <div role="alert" className="px-5 text-sm text-rose-300">{error}</div>}
        {/* Full-resolution image + optional face bounding boxes */}
        <div className="relative flex min-h-0 flex-1 items-center justify-center p-6">
          {index > 0 && (
            <button
              type="button"
              onClick={() => onNavigate(-1)}
              className="absolute left-4 z-10 rounded-full bg-zinc-900/80 p-2.5 text-zinc-200 ring-1 ring-zinc-700/70 transition hover:bg-zinc-800 cursor-pointer"
              aria-label="Previous photo"
            >
              <ChevronLeft className="h-5 w-5" />
            </button>
          )}

          <div
            onDoubleClick={() => setZoom((z) => (z === 1 ? 2 : 1))}
            onWheel={(e) => {
              const delta = e.deltaY < 0 ? 0.15 : -0.15;
              setZoom((z) => Math.min(4, Math.max(0.5, Number((z + delta).toFixed(2)))));
            }}
            style={{ transform: `scale(${zoom})` }}
            className="relative inline-flex max-h-full max-w-full items-center justify-center transition-transform duration-150"
          >
            <img
              src={`${baseUrl}/api/media/full/${photoId}`}
              alt={detail?.file_name ?? "Photo"}
              className="block max-h-[calc(100vh-7rem)] max-w-full rounded-lg object-contain shadow-2xl select-none"
            />
            {showFaces &&
              detail?.faces.map((face) => (
                <div
                  key={face.id}
                  style={{
                    left: `${face.bbox_x1 * 100}%`,
                    top: `${face.bbox_y1 * 100}%`,
                    width: `${(face.bbox_x2 - face.bbox_x1) * 100}%`,
                    height: `${(face.bbox_y2 - face.bbox_y1) * 100}%`,
                  }}
                  className="absolute rounded-md border-2 border-indigo-400/90 shadow-[0_0_0_1px_rgba(0,0,0,0.6)]"
                >
                  {(face.person_name || face.person_cluster_id != null) && (
                    <div className="absolute -bottom-6 left-0 flex items-center gap-1 rounded bg-indigo-600/95 px-1.5 py-0.5 text-[10px] font-medium whitespace-nowrap text-white shadow">
                      <span>{face.person_name ?? `Person #${face.person_cluster_id}`}</span>
                      {face.person_cluster_id != null && (
                        <>
                          <button
                            type="button"
                            title="Set as person avatar"
                            onClick={(e) => {
                              e.stopPropagation();
                              void setPersonAvatar(baseUrl, face.person_cluster_id!, face.id).then(
                                () => onPeopleChanged?.()
                              ).catch(err => setError(err instanceof Error ? err.message : "Face update failed"));
                            }}
                            className="rounded p-0.5 hover:bg-indigo-500 cursor-pointer"
                          >
                            <UserCheck className="h-2.5 w-2.5" />
                          </button>
                          <button
                            type="button"
                            title="Remove misclassified face"
                            onClick={(e) => {
                              e.stopPropagation();
                              void removePersonFace(baseUrl, face.person_cluster_id!, face.id).then(
                                () => {
                                  setDetail((prev) =>
                                    prev
                                      ? {
                                          ...prev,
                                          faces: prev.faces.map((f) =>
                                            f.id === face.id
                                              ? { ...f, person_cluster_id: null, person_name: null }
                                              : f
                                          ),
                                        }
                                      : prev
                                  );
                                  onPeopleChanged?.();
                                }
                              ).catch(err => setError(err instanceof Error ? err.message : "Face update failed"));
                            }}
                            className="rounded p-0.5 text-rose-200 hover:bg-rose-600 cursor-pointer"
                          >
                            <Trash2 className="h-2.5 w-2.5" />
                          </button>
                        </>
                      )}
                    </div>
                  )}
                </div>
              ))}
          </div>

          {index < total - 1 && (
            <button
              type="button"
              onClick={() => onNavigate(1)}
              className="absolute right-4 z-10 rounded-full bg-zinc-900/80 p-2.5 text-zinc-200 ring-1 ring-zinc-700/70 transition hover:bg-zinc-800 cursor-pointer"
              aria-label="Next photo"
            >
              <ChevronRight className="h-5 w-5" />
            </button>
          )}
        </div>
      </div>

      {/* EXIF & Clustering Inspector Drawer */}
      {showExif && (
        <aside className="flex w-80 shrink-0 flex-col overflow-y-auto border-l border-zinc-800 bg-zinc-950/95 p-5 text-xs">
          <h3 className="text-sm font-semibold text-white">Details & EXIF</h3>

          {!detail ? (
            <p className="mt-4 text-zinc-500">{error ?? "Loading metadata..."}</p>
          ) : (
            <div className="mt-4 space-y-5">
              <div>
                <div className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
                  File
                </div>
                <dl className="mt-2 space-y-1.5 text-zinc-300">
                  <div className="flex justify-between gap-2">
                    <dt className="text-zinc-500">Name</dt>
                    <dd className="truncate font-medium text-right">{detail.file_name}</dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-zinc-500">Dimensions</dt>
                    <dd className="tabular-nums">
                      {detail.width && detail.height ? `${detail.width} × ${detail.height}` : "—"}
                    </dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-zinc-500">Size</dt>
                    <dd className="tabular-nums">{formatBytes(detail.file_size)}</dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-zinc-500">Date</dt>
                    <dd className="text-right">
                      {new Date(detail.taken_at || detail.effective_at).toLocaleString()}
                    </dd>
                  </div>
                </dl>
              </div>

              {(detail.camera_make || detail.camera_model || Object.keys(detail.exif).length > 0) && (
                <div className="border-t border-zinc-800/80 pt-4">
                  <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
                    <Camera className="h-3.5 w-3.5" />
                    Camera & Exposure
                  </div>
                  <dl className="mt-2 space-y-1.5 text-zinc-300">
                    {(detail.camera_make || detail.camera_model) && (
                      <div className="flex justify-between gap-2">
                        <dt className="text-zinc-500">Body</dt>
                        <dd className="truncate text-right">
                          {[detail.camera_make, detail.camera_model].filter(Boolean).join(" ")}
                        </dd>
                      </div>
                    )}
                    {detail.lens_model && (
                      <div className="flex justify-between gap-2">
                        <dt className="text-zinc-500">Lens</dt>
                        <dd className="truncate text-right">{detail.lens_model}</dd>
                      </div>
                    )}
                    {detail.exif.focal_length_mm !== undefined && (
                      <div className="flex justify-between gap-2">
                        <dt className="text-zinc-500">Focal Length</dt>
                        <dd>{String(detail.exif.focal_length_mm)} mm</dd>
                      </div>
                    )}
                    {detail.exif.aperture !== undefined && (
                      <div className="flex justify-between gap-2">
                        <dt className="text-zinc-500">Aperture</dt>
                        <dd>f/{String(detail.exif.aperture)}</dd>
                      </div>
                    )}
                    {detail.exif.exposure_time !== undefined && (
                      <div className="flex justify-between gap-2">
                        <dt className="text-zinc-500">Shutter</dt>
                        <dd>{String(detail.exif.exposure_time)}</dd>
                      </div>
                    )}
                    {detail.exif.iso !== undefined && (
                      <div className="flex justify-between gap-2">
                        <dt className="text-zinc-500">ISO</dt>
                        <dd>{String(detail.exif.iso)}</dd>
                      </div>
                    )}
                  </dl>
                </div>
              )}

              {(detail.gps_lat != null || detail.trip_name) && (
                <div className="border-t border-zinc-800/80 pt-4">
                  <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
                    <MapPin className="h-3.5 w-3.5" />
                    Location & Trip
                  </div>
                  <div className="mt-2 space-y-2">
                    {detail.trip_cluster_id && detail.trip_name && (
                      <button
                        type="button"
                        onClick={() => {
                          onApplyFilter(
                            { trip_id: detail.trip_cluster_id!, label: detail.trip_name! },
                            "photos"
                          );
                          onClose();
                        }}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500/15 px-2.5 py-1 text-xs font-medium text-sky-300 ring-1 ring-sky-500/30 hover:bg-sky-500/25 cursor-pointer"
                      >
                        <MapPin className="h-3 w-3" />
                        {detail.trip_name}
                      </button>
                    )}
                    {detail.gps_lat != null && detail.gps_lon != null && (
                      <p className="text-[11px] text-zinc-500 tabular-nums">
                        {detail.gps_lat.toFixed(5)}, {detail.gps_lon.toFixed(5)}
                      </p>
                    )}
                  </div>
                </div>
              )}

              {detail.faces.length > 0 && (
                <div className="border-t border-zinc-800/80 pt-4">
                  <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
                    <User className="h-3.5 w-3.5" />
                    People
                  </div>
                  <div className="mt-2 flex flex-wrap gap-1.5">
                    {detail.faces.map((f) =>
                      f.person_cluster_id && f.person_name ? (
                        <button
                          key={f.id}
                          type="button"
                          onClick={() => {
                            onApplyFilter(
                              { person_id: f.person_cluster_id!, label: f.person_name! },
                              "photos"
                            );
                            onClose();
                          }}
                          className="rounded-full bg-indigo-500/15 px-2.5 py-1 text-[11px] font-medium text-indigo-300 ring-1 ring-indigo-500/30 hover:bg-indigo-500/25 cursor-pointer"
                        >
                          {f.person_name}
                        </button>
                      ) : (
                        <span
                          key={f.id}
                          className="rounded-full bg-zinc-900 px-2.5 py-1 text-[11px] text-zinc-500 ring-1 ring-zinc-800"
                        >
                          Unassigned face
                        </span>
                      )
                    )}
                  </div>
                </div>
              )}

              {(detail.categories.length > 0 || detail.scene_theme_label) && (
                <div className="border-t border-zinc-800/80 pt-4">
                  <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
                    <Layers className="h-3.5 w-3.5" />
                    Scenes & Themes
                  </div>
                  <div className="mt-2 space-y-2">
                    {detail.categories.map((cat) => (
                      <button
                        key={cat.category_name}
                        type="button"
                        onClick={() => {
                          onApplyFilter(
                            { category: cat.category_name, label: cat.category_name },
                            "photos"
                          );
                          onClose();
                        }}
                        className="flex w-full items-center justify-between rounded-lg bg-zinc-900 px-2.5 py-1.5 text-left hover:bg-zinc-800 cursor-pointer"
                      >
                        <span className="truncate text-zinc-200">{cat.category_name}</span>
                        <span className="text-[11px] text-zinc-500 tabular-nums">
                          {Math.round(cat.score * 100)}%
                        </span>
                      </button>
                    ))}
                    {detail.scene_cluster_id && detail.scene_theme_label && (
                      <button
                        type="button"
                        onClick={() => {
                          onApplyFilter(
                            {
                              scene_cluster_id: detail.scene_cluster_id!,
                              label: detail.scene_theme_label!,
                            },
                            "photos"
                          );
                          onClose();
                        }}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-amber-500/15 px-2.5 py-1 text-[11px] font-medium text-amber-300 ring-1 ring-amber-500/30 hover:bg-amber-500/25 cursor-pointer"
                      >
                        <Sparkles className="h-3 w-3" />
                        {detail.scene_theme_label}
                      </button>
                    )}
                  </div>
                </div>
              )}

              <div className="border-t border-zinc-800/80 pt-4">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
                  Source Path
                </div>
                <p className="mt-1 break-all text-[11px] text-zinc-500">
                  {detail.file_path}
                </p>
              </div>
            </div>
          )}
        </aside>
      )}
    </div>
  );
}
