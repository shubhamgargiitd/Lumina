import { useState } from "react";
import { Calendar, Check, MapPin, Pencil, X } from "lucide-react";
import type { TripCluster } from "../api/types";

interface TripsViewProps {
  baseUrl: string;
  trips: TripCluster[];
  loading: boolean;
  onSelectTrip: (trip: TripCluster) => void;
  onRenameTrip: (tripId: number, name: string) => Promise<void>;
}

export function TripsView({
  baseUrl,
  trips,
  loading,
  onSelectTrip,
  onRenameTrip,
}: TripsViewProps) {
  const [error, setError] = useState<string | null>(null);
  const [editingId, setEditingId] = useState<number | null>(null);
  const [draftName, setDraftName] = useState("");

  const startEdit = (trip: TripCluster) => {
    setEditingId(trip.id);
    setDraftName(trip.name);
  };

  const commitEdit = async (tripId: number) => {
    const trimmed = draftName.trim();
    if (!trimmed) {
      setEditingId(null);
      return;
    }
    try {
      await onRenameTrip(tripId, trimmed);
      setEditingId(null);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not rename this trip");
    }
  };

  if (loading && trips.length === 0) {
    return (
      <div className="flex h-full items-center justify-center text-sm text-zinc-400">
        Loading trips...
      </div>
    );
  }

  if (trips.length === 0) {
    return (
      <div className="flex h-full flex-col items-center justify-center px-6 text-center">
        <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-zinc-900 text-zinc-500 ring-1 ring-zinc-800">
          <MapPin className="h-7 w-7" />
        </div>
        <h2 className="text-base font-medium text-zinc-200">No GPS trips detected</h2>
        <p className="mt-1 max-w-sm text-xs text-zinc-500">
          Photos containing EXIF GPS coordinates are clustered geographically and split when visits are over 48 hours apart.
        </p>
      </div>
    );
  }

  return (
    <div className="h-full overflow-y-auto p-6">
      {error && <p role="alert" className="text-sm text-rose-300">{error}</p>}
      <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
        {trips.map((trip) => {
          const isEditing = editingId === trip.id;
          return (
            <div
              key={trip.id}
              className="group overflow-hidden rounded-2xl border border-zinc-800/80 bg-zinc-900/50 transition hover:border-zinc-700 hover:bg-zinc-900"
            >
              <button
                type="button"
                onClick={() => onSelectTrip(trip)}
                className="relative aspect-[16/10] w-full overflow-hidden bg-zinc-800 cursor-pointer"
              >
                {trip.cover_thumbnail_url ? (
                  <img
                    src={`${baseUrl}${trip.cover_thumbnail_url}`}
                    alt={trip.name}
                    loading="lazy"
                    className="h-full w-full object-cover transition duration-300 group-hover:scale-105"
                  />
                ) : (
                  <div className="flex h-full w-full items-center justify-center text-zinc-600">
                    <MapPin className="h-8 w-8" />
                  </div>
                )}
                <div className="absolute right-2.5 bottom-2.5 rounded-full bg-zinc-950/80 px-2.5 py-0.5 text-[11px] font-medium text-zinc-200 backdrop-blur tabular-nums">
                  {trip.photo_count} photos
                </div>
              </button>

              <div className="p-3.5">
                {isEditing ? (
                  <div className="flex items-center gap-1">
                    <input
                      autoFocus
                      value={draftName}
                      onChange={(e) => setDraftName(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") void commitEdit(trip.id);
                        if (e.key === "Escape") setEditingId(null);
                      }}
                      className="min-w-0 flex-1 rounded border border-indigo-500/60 bg-zinc-950 px-2 py-1 text-xs text-white outline-none"
                    />
                    <button
                      type="button"
                      onClick={() => void commitEdit(trip.id)}
                      className="rounded p-1 text-emerald-400 hover:bg-zinc-800 cursor-pointer"
                    >
                      <Check className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={() => setEditingId(null)}
                      className="rounded p-1 text-zinc-400 hover:bg-zinc-800 cursor-pointer"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ) : (
                  <div className="flex items-start justify-between gap-2">
                    <button
                      type="button"
                      onClick={() => onSelectTrip(trip)}
                      className="truncate text-left text-sm font-semibold text-zinc-100 hover:text-indigo-300 cursor-pointer"
                    >
                      {trip.name}
                    </button>
                    <button
                      type="button"
                      title="Rename trip"
                      onClick={() => startEdit(trip)}
                      className="shrink-0 rounded p-1 text-zinc-500 opacity-0 transition hover:bg-zinc-800 hover:text-zinc-200 group-hover:opacity-100 cursor-pointer"
                    >
                      <Pencil className="h-3 w-3" />
                    </button>
                  </div>
                )}

                <div className="mt-1.5 flex items-center gap-3 text-[11px] text-zinc-500">
                  <span className="flex items-center gap-1 truncate">
                    <MapPin className="h-3 w-3 shrink-0" />
                    {trip.place_name || `${trip.center_lat.toFixed(2)}, ${trip.center_lon.toFixed(2)}`}
                  </span>
                  {trip.start_at && (
                    <span className="flex shrink-0 items-center gap-1">
                      <Calendar className="h-3 w-3" />
                      {new Date(trip.start_at).toLocaleDateString()}
                    </span>
                  )}
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
