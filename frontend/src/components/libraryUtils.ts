import type { Density, PersonCluster, PhotoFilter, PhotoSummary } from "../api/types";

export const selectionLimit = 5000;
export const densities: Density[] = ["compact", "comfortable", "large"];

export function photoCount(n: number) {
  return `${n.toLocaleString()} ${n === 1 ? "photo" : "photos"}`;
}

export function folderName(path: string) {
  return path.split(/[\\/]/).filter(Boolean).pop() || path;
}

export function displayDate(value: string) {
  const day = value.slice(0, 10);
  const d = new Date(day + "T12:00:00");
  return Number.isNaN(d.getTime()) ? day : d.toLocaleDateString(undefined,
    { year: "numeric", month: "short", day: "numeric" });
}

export function readDensity(): Density {
  const stored = localStorage.getItem("lumina.density");
  return densities.find(d => d === stored) ?? "comfortable";
}

export function filterTags(
  f: PhotoFilter,
  people: readonly PersonCluster[] = []
): { key: keyof PhotoFilter; label: string }[] {
  const tags: { key: keyof PhotoFilter; label: string }[] = [];
  if (f.date_from) tags.push({ key: "date_from", label: "From " + displayDate(f.date_from) });
  if (f.date_to) tags.push({ key: "date_to", label: "To " + displayDate(f.date_to) });
  if (f.person_id != null) {
    const person = people.find((p) => p.id === f.person_id);
    tags.push({ key: "person_id", label: person ? `Person: ${person.name}` : `Person #${f.person_id}` });
  }
  if (f.camera) tags.push({ key: "camera", label: "Camera: " + f.camera });
  if (f.orientation) tags.push({ key: "orientation", label: f.orientation[0].toUpperCase() + f.orientation.slice(1) });
  if (f.has_gps != null) tags.push({ key: "has_gps", label: f.has_gps ? "With location" : "No location" });
  if (f.has_faces != null) tags.push({ key: "has_faces", label: f.has_faces ? "With faces" : "No faces" });
  if (f.favorite) tags.push({ key: "favorite", label: "Favorites" });
  if (f.unfiled) tags.push({ key: "unfiled", label: "Not in an album" });
  return tags;
}

export function canGroupPhotos(filter: PhotoFilter, query: string) {
  return !query && !filter.filename && !filter.similar_to && !filter.album_id &&
    filter.person_id == null && filter.trip_id == null && !filter.category &&
    filter.scene_cluster_id == null && !filterTags(filter).length;
}

export function favoriteOf(photo: Pick<PhotoSummary, "id" | "favorite">, overrides: Map<number, boolean>) {
  return overrides.get(photo.id) ?? Boolean(photo.favorite);
}

export function extendSelection(selected: Map<number, PhotoSummary>, photos: PhotoSummary[], remove = false) {
  const next = new Map(selected);
  for (const photo of photos) {
    if (remove) next.delete(photo.id);
    else next.set(photo.id, photo);
  }
  if (next.size > selectionLimit) throw new Error(`Select up to ${selectionLimit.toLocaleString()} photos at a time.`);
  return next;
}
