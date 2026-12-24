import { Album, Camera, Layers, MapPin, ScanSearch, Sparkles, User } from "lucide-react";
import type { PhotoDetail, PhotoFilter } from "../api/types";

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

interface LightboxInspectorDrawerProps {
  detail: PhotoDetail | null;
  error: string | null;
  focusRingClass: string;
  onAddToAlbum?: () => void;
  onSimilar?: () => void;
  onApplyFilter: (filter: PhotoFilter, targetTab?: "photos") => void;
  onClose: () => void;
}

export function LightboxInspectorDrawer({
  detail,
  error,
  focusRingClass,
  onAddToAlbum,
  onSimilar,
  onApplyFilter,
  onClose,
}: LightboxInspectorDrawerProps) {
  return (
    <aside className="flex w-72 shrink-0 flex-col overflow-y-auto border-l border-zinc-800/80 bg-zinc-950/95 p-4 text-xs lg:w-80 lg:p-5">
      <div className="flex items-center justify-between">
        <h3 className="text-sm font-semibold tracking-tight text-zinc-100">Details &amp; EXIF</h3>
        <span className="rounded-md bg-zinc-900 px-1.5 py-0.5 font-mono text-[10px] text-zinc-500 ring-1 ring-zinc-800">
          I
        </span>
      </div>

      {!detail ? (
        <p className="mt-4 text-zinc-500">{error ?? "Loading metadata..."}</p>
      ) : (
        <div className="mt-4 space-y-4">
          <div className="flex flex-wrap gap-2">
            {onAddToAlbum && (
              <button className="surface-btn h-8 flex-1 px-2 text-xs" onClick={onAddToAlbum}>
                <Album size={14} />Add to album
              </button>
            )}
            {onSimilar && (
              <button className="surface-btn h-8 flex-1 px-2 text-xs" onClick={onSimilar}>
                <ScanSearch size={14} />Find similar
              </button>
            )}
          </div>
          <section className="rounded-xl border border-zinc-800/70 bg-zinc-900/40 p-3">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
              File
            </div>
            <dl className="mt-2 space-y-1.5 text-zinc-300">
              <div className="flex justify-between gap-2">
                <dt className="text-zinc-500">Name</dt>
                <dd className="truncate font-medium text-right text-zinc-100">
                  {detail.file_name}
                </dd>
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
          </section>

          {(detail.camera_make || detail.camera_model || Object.keys(detail.exif).length > 0) && (
            <section className="rounded-xl border border-zinc-800/70 bg-zinc-900/40 p-3">
              <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
                <Camera className="h-3.5 w-3.5 text-indigo-400/80" />
                Camera &amp; Exposure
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
                    <dd className="tabular-nums">{String(detail.exif.focal_length_mm)} mm</dd>
                  </div>
                )}
                {detail.exif.aperture !== undefined && (
                  <div className="flex justify-between gap-2">
                    <dt className="text-zinc-500">Aperture</dt>
                    <dd className="tabular-nums">f/{String(detail.exif.aperture)}</dd>
                  </div>
                )}
                {detail.exif.exposure_time !== undefined && (
                  <div className="flex justify-between gap-2">
                    <dt className="text-zinc-500">Shutter</dt>
                    <dd className="tabular-nums">{String(detail.exif.exposure_time)}</dd>
                  </div>
                )}
                {detail.exif.iso !== undefined && (
                  <div className="flex justify-between gap-2">
                    <dt className="text-zinc-500">ISO</dt>
                    <dd className="tabular-nums">{String(detail.exif.iso)}</dd>
                  </div>
                )}
              </dl>
            </section>
          )}

          {(detail.gps_lat != null || detail.trip_name) && (
            <section className="rounded-xl border border-zinc-800/70 bg-zinc-900/40 p-3">
              <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
                <MapPin className="h-3.5 w-3.5 text-indigo-400/80" />
                Location &amp; Trip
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
                    className={`inline-flex items-center gap-1.5 rounded-lg bg-indigo-500/15 px-2.5 py-1 text-xs font-medium text-indigo-300 ring-1 ring-indigo-500/30 transition hover:bg-indigo-500/25 cursor-pointer ${focusRingClass}`}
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
            </section>
          )}

          {detail.faces.length > 0 && (
            <section className="rounded-xl border border-zinc-800/70 bg-zinc-900/40 p-3">
              <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
                <User className="h-3.5 w-3.5 text-indigo-400/80" />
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
                      className={`rounded-full bg-indigo-500/15 px-2.5 py-1 text-[11px] font-medium text-indigo-300 ring-1 ring-indigo-500/30 transition hover:bg-indigo-500/25 cursor-pointer ${focusRingClass}`}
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
            </section>
          )}

          {(detail.categories.length > 0 || detail.scene_theme_label) && (
            <section className="rounded-xl border border-zinc-800/70 bg-zinc-900/40 p-3">
              <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
                <Layers className="h-3.5 w-3.5 text-violet-400/80" />
                Scenes &amp; Themes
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
                    className={`flex w-full items-center justify-between rounded-lg bg-zinc-900/90 px-2.5 py-1.5 text-left ring-1 ring-zinc-800/80 transition hover:bg-zinc-800 cursor-pointer ${focusRingClass}`}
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
                    className={`inline-flex items-center gap-1.5 rounded-lg bg-violet-500/15 px-2.5 py-1 text-[11px] font-medium text-violet-300 ring-1 ring-violet-500/30 transition hover:bg-violet-500/25 cursor-pointer ${focusRingClass}`}
                  >
                    <Sparkles className="h-3 w-3" />
                    {detail.scene_theme_label}
                  </button>
                )}
              </div>
            </section>
          )}

          <section className="rounded-xl border border-zinc-800/70 bg-zinc-900/40 p-3">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-zinc-500">
              Source Path
            </div>
            <p className="mt-1 break-all text-[11px] text-zinc-500">
              {detail.file_path}
            </p>
          </section>
        </div>
      )}
    </aside>
  );
}
