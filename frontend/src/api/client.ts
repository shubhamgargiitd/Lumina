import { invoke } from "@tauri-apps/api/core";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import type {
  BatchMergePreviewResponse,
  BatchMergeResponse,
  CacheRebuildResponse,
  CacheStatsResponse,
  CategoriesResponse,
  DeleteFaceRejectionResponse,
  DeleteRejectionResponse,
  DismissSuggestionResponse,
  DismissUnassignedFaceResponse,
  DuplicatesResponse,
  FaceAssignmentPreviewResponse,
  FaceAssignmentResponse,
  FaceRejectionsListResponse,
  FolderItem,
  HealthResponse,
  Library,
  MembershipResult,
  PeopleListResponse,
  PersonCluster,
  PersonFacesResponse,
  PersonSuggestionsResponse,
  PhotoDetail,
  PhotoFilter,
  PhotoListResponse,
  RejectionsListResponse,
  RejectSuggestionResponse,
  RejectUnassignedFaceResponse,
  RestoreDismissedResponse,
  ReviewPairs,
  SearchResponse,
  SettingsPayload,
  StackActionResponse,
  StackCoversCompareResponse,
  StackDetailsResponse,
  StackReviewListResponse,
  StatsResponse,
  TripCluster,
  UnassignedFacesResponse,
  UndoFaceAssignmentResponse,
  UndoMergeResponse,
} from "./types";

declare global {
  interface Window {
    __TAURI_INTERNALS__?: unknown;
  }
}

export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && Boolean(window.__TAURI_INTERNALS__);
}

export interface BackendConnection {
  url: string;
  token: string;
}

const SESSION_TOKEN_HEADER = "X-Lumina-Token";
let activeBackendToken = "";

export function setBackendToken(token: string): void {
  activeBackendToken = token;
}

export function hasBackendToken(): boolean {
  return Boolean(activeBackendToken);
}

export async function resolveBackendConnection(): Promise<BackendConnection> {
  if (isTauriRuntime()) {
    try {
      const conn = await invoke<BackendConnection>("get_backend_connection");
      if (conn && typeof conn.url === "string" && conn.url) {
        const token = typeof conn.token === "string" ? conn.token : "";
        setBackendToken(token);
        return { url: conn.url.replace(/\/+$/, ""), token };
      }
    } catch {
      // Fallback to legacy IPC command below if shell predates session auth
    }
    try {
      const url = await invoke<string>("get_backend_url");
      if (url) {
        setBackendToken("");
        return { url: url.replace(/\/+$/, ""), token: "" };
      }
    } catch {
      // Fallback below if command unavailable
    }
  }
  const envUrl = import.meta.env.VITE_API_URL as string | undefined;
  const envToken = (import.meta.env.VITE_LUMINA_SESSION_TOKEN as string | undefined) ?? "";
  setBackendToken(envToken);
  return { url: (envUrl || "http://127.0.0.1:8765").replace(/\/+$/, ""), token: envToken };
}

export async function resolveBackendUrl(): Promise<string> {
  return (await resolveBackendConnection()).url;
}

export async function establishBackendSession(
  baseUrl: string,
  signal?: AbortSignal
): Promise<void> {
  if (!activeBackendToken) return;
  const res = await fetch(`${baseUrl}/api/auth/session`, {
    method: "POST",
    credentials: "include",
    signal,
    headers: { [SESSION_TOKEN_HEADER]: activeBackendToken },
  });
  if (!res.ok) {
    throw new Error(`Session handshake failed (HTTP ${res.status})`);
  }
}

export interface BackupStatus {
  count: number;
  latest: string | null;
  latest_ms: number | null;
  warning: string | null;
}

export function fetchBackups(baseUrl: string) {
  return apiJson<BackupStatus>(baseUrl, "/api/backups");
}

export function createBackup(baseUrl: string) {
  return apiJson<BackupStatus>(baseUrl, "/api/backups", { method: "POST" });
}

export async function pickFolderNative(): Promise<string | null> {
  if (isTauriRuntime()) {
    const selected = await openDialog({
      directory: true,
      multiple: false,
      title: "Select Photo Folder",
    });
    if (typeof selected === "string" && selected.trim()) {
      return selected;
    }
    return null;
  }
  const fallback = window.prompt("Enter folder path to scan:");
  return fallback && fallback.trim() ? fallback.trim() : null;
}

async function apiJson<T>(baseUrl: string, path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${baseUrl}${path}`, {
    ...init,
    headers: {
      ...(init?.body ? { "Content-Type": "application/json" } : {}),
      ...(activeBackendToken ? { [SESSION_TOKEN_HEADER]: activeBackendToken } : {}),
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    let message = text || `HTTP ${res.status}`;
    if (text) {
      try {
        const parsed = JSON.parse(text) as { detail?: string | { message?: string } };
        if (typeof parsed.detail === "string") {
          message = parsed.detail;
        } else if (parsed.detail && typeof parsed.detail.message === "string") {
          message = parsed.detail.message;
        }
      } catch {
        // Keep raw text when response is not JSON
      }
    }
    throw new Error(message);
  }
  return (await res.json()) as T;
}

export async function fetchHealth(baseUrl: string): Promise<HealthResponse> {
  return apiJson<HealthResponse>(baseUrl, "/health");
}

export async function fetchStats(baseUrl: string, signal?: AbortSignal): Promise<StatsResponse> {
  return apiJson<StatsResponse>(baseUrl, "/api/stats", { signal });
}

export async function fetchFolders(baseUrl: string, signal?: AbortSignal): Promise<FolderItem[]> {
  const res = await apiJson<{ items: FolderItem[] }>(baseUrl, "/api/folders", { signal });
  return res.items;
}

export async function addFolder(
  baseUrl: string,
  path: string,
  triggerScan = true
): Promise<{ folder: FolderItem; job_id: string | null }> {
  return apiJson(baseUrl, "/api/folders", {
    method: "POST",
    body: JSON.stringify({ path, trigger_scan: triggerScan }),
  });
}

export async function rescanFolder(
  baseUrl: string,
  folderId: number,
  verifyHashes = false
): Promise<{ job_id: string }> {
  const query = verifyHashes ? "?verify_hashes=true" : "";
  return apiJson(baseUrl, `/api/folders/${folderId}/rescan${query}`, { method: "POST" });
}

export async function deleteFolder(baseUrl: string, folderId: number): Promise<void> {
  await apiJson(baseUrl, `/api/folders/${folderId}`, { method: "DELETE" });
}

export function editStack(
  baseUrl: string,
  id: string,
  change: { cover: number } | { expanded: boolean } | { resetCover: boolean }
) {
  const query =
    "cover" in change
      ? "cover=" + change.cover
      : "resetCover" in change
      ? "reset_cover=" + change.resetCover
      : "expanded=" + change.expanded;
  return apiJson(baseUrl, "/api/stacks/" + encodeURIComponent(id) + "?" + query, { method: "PATCH" });
}

export async function fetchStackCovers(
  baseUrl: string,
  stackId: string,
  signal?: AbortSignal
): Promise<StackCoversCompareResponse> {
  return apiJson<StackCoversCompareResponse>(
    baseUrl,
    `/api/stacks/${encodeURIComponent(stackId)}/covers`,
    { signal }
  );
}

export async function fetchStackDetails(
  baseUrl: string,
  stackId: string
): Promise<StackDetailsResponse> {
  return apiJson<StackDetailsResponse>(baseUrl, `/api/stacks/${encodeURIComponent(stackId)}`);
}

export async function removeStackOutlier(
  baseUrl: string,
  stackId: string,
  photoId: number
): Promise<StackActionResponse> {
  return apiJson<StackActionResponse>(
    baseUrl,
    `/api/stacks/${encodeURIComponent(stackId)}/remove-outlier`,
    { method: "POST", body: JSON.stringify({ photo_id: photoId }) }
  );
}

export async function splitWrongStack(
  baseUrl: string,
  stackId: string
): Promise<StackActionResponse> {
  return apiJson<StackActionResponse>(
    baseUrl,
    `/api/stacks/${encodeURIComponent(stackId)}/split`,
    { method: "POST" }
  );
}

export async function mergePhotosIntoStack(
  baseUrl: string,
  opts: { photoIds: number[]; groupType?: string; coverPhotoId?: number }
): Promise<StackActionResponse> {
  return apiJson<StackActionResponse>(baseUrl, "/api/stacks/merge", {
    method: "POST",
    body: JSON.stringify({
      photo_ids: opts.photoIds,
      group_type: opts.groupType ?? "similar_stack",
      ...(opts.coverPhotoId !== undefined ? { cover_photo_id: opts.coverPhotoId } : {}),
    }),
  });
}

export async function undoLastStackCorrection(baseUrl: string): Promise<StackActionResponse> {
  return apiJson<StackActionResponse>(baseUrl, "/api/stacks/undo", { method: "POST" });
}

export async function fetchStackReviewSuggestions(
  baseUrl: string,
  signal?: AbortSignal
): Promise<StackReviewListResponse> {
  return apiJson<StackReviewListResponse>(baseUrl, "/api/stacks/suggestions", { signal });
}

export async function resolveStackReviewSuggestion(
  baseUrl: string,
  suggestionId: number,
  action: "accept" | "dismiss" | "reject"
): Promise<StackActionResponse> {
  return apiJson<StackActionResponse>(
    baseUrl,
    `/api/stacks/suggestions/${suggestionId}/resolve`,
    { method: "POST", body: JSON.stringify({ action }) }
  );
}

export function fetchLibrary(baseUrl: string) {
  return apiJson<Library>(baseUrl, "/api/library");
}

export function createAlbum(baseUrl: string, name: string, photoIds: number[] = []) {
  return apiJson<MembershipResult & { album_id: number }>(baseUrl, "/api/albums", {
    method: "POST", body: JSON.stringify({ name, photo_ids: photoIds }),
  });
}

export function renameAlbum(baseUrl: string, albumId: number, name: string) {
  return apiJson(baseUrl, `/api/albums/${albumId}`, {
    method: "PATCH", body: JSON.stringify({ name }),
  });
}

export function deleteAlbum(baseUrl: string, albumId: number) {
  return apiJson(baseUrl, `/api/albums/${albumId}`, { method: "DELETE" });
}

export function changeAlbumPhotos(baseUrl: string, albumId: number, photoIds: number[], present: boolean) {
  return apiJson<MembershipResult>(baseUrl, `/api/albums/${albumId}/photos`, {
    method: "PUT", body: JSON.stringify({ photo_ids: photoIds, present }),
  });
}

export function changeFavorites(baseUrl: string, photoIds: number[], present: boolean) {
  return apiJson<MembershipResult>(baseUrl, "/api/favorites", {
    method: "PUT", body: JSON.stringify({ photo_ids: photoIds, present }),
  });
}

function addFilters(params: URLSearchParams, filter?: PhotoFilter) {
  if (!filter) return;
  for (const key of ["folder_id", "person_id", "trip_id", "category", "scene_cluster_id",
    "date_from", "date_to", "album_id", "favorite", "unfiled", "has_gps", "has_faces",
    "orientation", "filename", "camera"] as const) {
    const value = filter[key];
    if (value != null && value !== "") params.set(key, String(value));
  }
}

export async function fetchPhotos(
  baseUrl: string,
  opts: {
    offset: number;
    limit: number;
    sort: "date_desc" | "date_asc";
    search?: string;
    grouped?: boolean;
    stacksOnly?: boolean;
    stackId?: string;
    filter?: PhotoFilter;
    signal?: AbortSignal;
  }
): Promise<PhotoListResponse> {
  const params = new URLSearchParams({
    offset: String(opts.offset),
    limit: String(opts.limit),
    sort: opts.sort,
  });
  if (opts.grouped) params.set("grouped", "true");
  if (opts.stacksOnly) params.set("stacks_only", "true");
  if (opts.stackId) params.set("stack_id", opts.stackId);
  if (opts.search?.trim()) params.set("search", opts.search.trim());
  addFilters(params, opts.filter);
  return apiJson<PhotoListResponse>(baseUrl, `/api/photos?${params.toString()}`, {
    signal: opts.signal,
  });
}

export async function fetchPhotoDetail(
  baseUrl: string,
  photoId: number,
  signal?: AbortSignal
): Promise<PhotoDetail> {
  return apiJson<PhotoDetail>(baseUrl, `/api/photos/${photoId}`, { signal });
}

export async function fetchPeople(
  baseUrl: string,
  signal?: AbortSignal
): Promise<PeopleListResponse> {
  return apiJson<PeopleListResponse>(baseUrl, "/api/people", { signal });
}

export async function renamePerson(
  baseUrl: string,
  personId: number,
  name: string
): Promise<PersonCluster> {
  return apiJson<PersonCluster>(baseUrl, `/api/people/${personId}`, {
    method: "PATCH",
    body: JSON.stringify({ name }),
  });
}

export async function fetchTrips(baseUrl: string, signal?: AbortSignal): Promise<TripCluster[]> {
  const res = await apiJson<{ items: TripCluster[] }>(baseUrl, "/api/trips", { signal });
  return res.items;
}

export async function renameTrip(
  baseUrl: string,
  tripId: number,
  name: string
): Promise<TripCluster> {
  return apiJson<TripCluster>(baseUrl, `/api/trips/${tripId}`, {
    method: "PATCH",
    body: JSON.stringify({ name }),
  });
}

export async function fetchCategories(
  baseUrl: string,
  signal?: AbortSignal
): Promise<CategoriesResponse> {
  return apiJson<CategoriesResponse>(baseUrl, "/api/categories", { signal });
}

export async function mergePeople(
  baseUrl: string,
  sourceId: number,
  targetId: number
): Promise<PersonCluster> {
  return apiJson<PersonCluster>(baseUrl, "/api/people/merge", {
    method: "POST",
    body: JSON.stringify({ source_id: sourceId, target_id: targetId }),
  });
}

export async function previewBatchMerge(
  baseUrl: string,
  targetId: number,
  sourceIds: number[],
  expectedVersion?: number
): Promise<BatchMergePreviewResponse> {
  return apiJson<BatchMergePreviewResponse>(baseUrl, "/api/people/merge/preview", {
    method: "POST",
    body: JSON.stringify({
      target_id: targetId,
      source_ids: sourceIds,
      ...(expectedVersion !== undefined ? { expected_version: expectedVersion } : {}),
    }),
  });
}

export async function batchMergePeople(
  baseUrl: string,
  opts: {
    targetId: number;
    sourceIds: number[];
    expectedVersion?: number;
    confirmCooccurrence?: boolean;
    confirmRejected?: boolean;
  }
): Promise<BatchMergeResponse> {
  return apiJson<BatchMergeResponse>(baseUrl, "/api/people/merge/batch", {
    method: "POST",
    body: JSON.stringify({
      target_id: opts.targetId,
      source_ids: opts.sourceIds,
      ...(opts.expectedVersion !== undefined ? { expected_version: opts.expectedVersion } : {}),
      confirm_cooccurrence: Boolean(opts.confirmCooccurrence),
      confirm_rejected: Boolean(opts.confirmRejected),
    }),
  });
}

export async function undoLastMerge(
  baseUrl: string,
  expectedVersion?: number
): Promise<UndoMergeResponse> {
  return apiJson<UndoMergeResponse>(baseUrl, "/api/people/merge/undo", {
    method: "POST",
    body: JSON.stringify(
      expectedVersion !== undefined ? { expected_version: expectedVersion } : {}
    ),
  });
}

export async function removePersonFace(
  baseUrl: string,
  personId: number,
  faceId: number
): Promise<{ status: string; person_id: number; face_id: number }> {
  return apiJson(baseUrl, `/api/people/${personId}/faces/${faceId}`, {
    method: "DELETE",
  });
}

export async function setPersonAvatar(
  baseUrl: string,
  personId: number,
  faceId: number
): Promise<PersonCluster> {
  return apiJson<PersonCluster>(baseUrl, `/api/people/${personId}/avatar`, {
    method: "PUT",
    body: JSON.stringify({ face_id: faceId }),
  });
}

export async function fetchPersonFaces(
  baseUrl: string,
  personId: number
): Promise<PersonFacesResponse> {
  return apiJson<PersonFacesResponse>(baseUrl, `/api/people/${personId}/faces`);
}

export async function fetchReviewPairs(baseUrl: string, minimum: number, signal?: AbortSignal): Promise<ReviewPairs> {
  return apiJson<ReviewPairs>(baseUrl, `/api/people/review-pairs?minimum=${minimum}`, { signal });
}

export async function fetchPersonSuggestions(
  baseUrl: string,
  personId: number,
  opts?: { limit?: number; includeDismissed?: boolean; signal?: AbortSignal }
): Promise<PersonSuggestionsResponse> {
  const params = new URLSearchParams();
  if (opts?.limit !== undefined) params.set("limit", String(opts.limit));
  if (opts?.includeDismissed) params.set("include_dismissed", "true");
  const q = params.toString();
  return apiJson<PersonSuggestionsResponse>(
    baseUrl,
    `/api/people/${personId}/suggestions${q ? `?${q}` : ""}`,
    opts?.signal ? { signal: opts.signal } : undefined
  );
}

export async function rejectPersonSuggestion(
  baseUrl: string,
  personId: number,
  candidateId: number,
  expectedVersion?: number,
  reason?: string
): Promise<RejectSuggestionResponse> {
  return apiJson<RejectSuggestionResponse>(
    baseUrl,
    `/api/people/${personId}/suggestions/reject`,
    {
      method: "POST",
      body: JSON.stringify({
        candidate_id: candidateId,
        ...(expectedVersion !== undefined ? { expected_version: expectedVersion } : {}),
        ...(reason !== undefined ? { reason } : {}),
      }),
    }
  );
}

export async function dismissPersonSuggestion(
  baseUrl: string,
  personId: number,
  candidateId: number,
  expectedVersion?: number
): Promise<DismissSuggestionResponse> {
  return apiJson<DismissSuggestionResponse>(
    baseUrl,
    `/api/people/${personId}/suggestions/dismiss`,
    {
      method: "POST",
      body: JSON.stringify({
        candidate_id: candidateId,
        ...(expectedVersion !== undefined ? { expected_version: expectedVersion } : {}),
      }),
    }
  );
}

export async function restoreDismissedSuggestions(
  baseUrl: string,
  personId: number
): Promise<RestoreDismissedResponse> {
  return apiJson<RestoreDismissedResponse>(
    baseUrl,
    `/api/people/${personId}/suggestions/restore-dismissed`,
    { method: "POST" }
  );
}

export async function fetchPairRejections(
  baseUrl: string
): Promise<RejectionsListResponse> {
  return apiJson<RejectionsListResponse>(baseUrl, "/api/people/rejections");
}

export async function deletePairRejection(
  baseUrl: string,
  rejectionId: number
): Promise<DeleteRejectionResponse> {
  return apiJson<DeleteRejectionResponse>(
    baseUrl,
    `/api/people/rejections/${rejectionId}`,
    { method: "DELETE" }
  );
}

export async function fetchUnassignedFaces(
  baseUrl: string,
  opts?: {
    targetPersonId?: number | null;
    mode?: "ranked" | "all";
    scoringMode?: "centroid" | "multi_exemplar";
    offset?: number;
    limit?: number;
    includeDismissed?: boolean;
    includeRejected?: boolean;
    signal?: AbortSignal;
  }
): Promise<UnassignedFacesResponse> {
  const params = new URLSearchParams();
  if (opts?.targetPersonId != null) params.set("target_person_id", String(opts.targetPersonId));
  if (opts?.mode) params.set("mode", opts.mode);
  if (opts?.scoringMode) params.set("scoring_mode", opts.scoringMode);
  if (opts?.offset !== undefined) params.set("offset", String(opts.offset));
  if (opts?.limit !== undefined) params.set("limit", String(opts.limit));
  if (opts?.includeDismissed) params.set("include_dismissed", "true");
  if (opts?.includeRejected) params.set("include_rejected", "true");
  const q = params.toString();
  return apiJson<UnassignedFacesResponse>(
    baseUrl,
    `/api/people/unassigned-faces${q ? `?${q}` : ""}`,
    opts?.signal ? { signal: opts.signal } : undefined
  );
}

export async function previewFaceAssignment(
  baseUrl: string,
  targetId: number,
  faceIds: number[],
  expectedVersion?: number
): Promise<FaceAssignmentPreviewResponse> {
  return apiJson<FaceAssignmentPreviewResponse>(
    baseUrl,
    "/api/people/unassigned-faces/preview",
    {
      method: "POST",
      body: JSON.stringify({
        target_id: targetId,
        face_ids: faceIds,
        ...(expectedVersion !== undefined ? { expected_version: expectedVersion } : {}),
      }),
    }
  );
}

export async function assignUnassignedFaces(
  baseUrl: string,
  opts: {
    targetId: number;
    faceIds: number[];
    expectedVersion?: number;
    allowRemovedRestore?: boolean;
  }
): Promise<FaceAssignmentResponse> {
  return apiJson<FaceAssignmentResponse>(
    baseUrl,
    "/api/people/unassigned-faces/assign",
    {
      method: "POST",
      body: JSON.stringify({
        target_id: opts.targetId,
        face_ids: opts.faceIds,
        ...(opts.expectedVersion !== undefined ? { expected_version: opts.expectedVersion } : {}),
        allow_removed_restore: Boolean(opts.allowRemovedRestore),
      }),
    }
  );
}

export async function undoLastFaceAssignment(
  baseUrl: string,
  expectedVersion?: number
): Promise<UndoFaceAssignmentResponse> {
  return apiJson<UndoFaceAssignmentResponse>(
    baseUrl,
    "/api/people/unassigned-faces/undo",
    {
      method: "POST",
      body: JSON.stringify(
        expectedVersion !== undefined ? { expected_version: expectedVersion } : {}
      ),
    }
  );
}

export async function rejectUnassignedFace(
  baseUrl: string,
  personId: number,
  faceId: number,
  expectedVersion?: number,
  reason?: string
): Promise<RejectUnassignedFaceResponse> {
  return apiJson<RejectUnassignedFaceResponse>(
    baseUrl,
    `/api/people/${personId}/missing-faces/reject`,
    {
      method: "POST",
      body: JSON.stringify({
        face_id: faceId,
        ...(expectedVersion !== undefined ? { expected_version: expectedVersion } : {}),
        ...(reason !== undefined ? { reason } : {}),
      }),
    }
  );
}

export async function dismissUnassignedFace(
  baseUrl: string,
  personId: number,
  faceId: number,
  expectedVersion?: number
): Promise<DismissUnassignedFaceResponse> {
  return apiJson<DismissUnassignedFaceResponse>(
    baseUrl,
    `/api/people/${personId}/missing-faces/dismiss`,
    {
      method: "POST",
      body: JSON.stringify({
        face_id: faceId,
        ...(expectedVersion !== undefined ? { expected_version: expectedVersion } : {}),
      }),
    }
  );
}

export async function restoreDismissedUnassignedFaces(
  baseUrl: string,
  personId: number
): Promise<RestoreDismissedResponse> {
  return apiJson<RestoreDismissedResponse>(
    baseUrl,
    `/api/people/${personId}/missing-faces/restore-dismissed`,
    { method: "POST" }
  );
}

export async function fetchFaceRejections(
  baseUrl: string,
  personId: number
): Promise<FaceRejectionsListResponse> {
  return apiJson<FaceRejectionsListResponse>(
    baseUrl,
    `/api/people/${personId}/missing-faces/rejections`
  );
}

export async function deleteFaceRejection(
  baseUrl: string,
  personId: number,
  rejectionId: number
): Promise<DeleteFaceRejectionResponse> {
  return apiJson<DeleteFaceRejectionResponse>(
    baseUrl,
    `/api/people/${personId}/missing-faces/rejections/${rejectionId}`,
    { method: "DELETE" }
  );
}

export async function fetchSettings(baseUrl: string): Promise<SettingsPayload> {
  return apiJson<SettingsPayload>(baseUrl, "/api/settings");
}

export async function updateSettings(
  baseUrl: string,
  patch: Partial<SettingsPayload>
): Promise<SettingsPayload> {
  return apiJson<SettingsPayload>(baseUrl, "/api/settings", {
    method: "PATCH",
    body: JSON.stringify({ ...patch, face_model_options: undefined }),
  });
}

export async function triggerRecluster(
  baseUrl: string
): Promise<{ job_id: string; status: string }> {
  return apiJson(baseUrl, "/api/jobs/recluster", { method: "POST" });
}

export async function fetchCacheStats(
  baseUrl: string
): Promise<CacheStatsResponse> {
  return apiJson<CacheStatsResponse>(baseUrl, "/api/cache/stats");
}

export async function rebuildCaches(
  baseUrl: string,
  refreshMedia = false
): Promise<CacheRebuildResponse> {
  const params = new URLSearchParams();
  if (refreshMedia) params.set("refresh_media", "true");
  const q = params.toString();
  return apiJson<CacheRebuildResponse>(
    baseUrl,
    `/api/cache/rebuild${q ? `?${q}` : ""}`,
    { method: "POST" }
  );
}

export async function searchPhotos(
  baseUrl: string,
  opts: {
    q?: string;
    offset: number;
    limit: number;
    sort?: "relevance" | "date_desc" | "date_asc";
    filter?: PhotoFilter;
    signal?: AbortSignal;
  }
): Promise<SearchResponse> {
  const params = new URLSearchParams({
    offset: String(opts.offset),
    limit: String(opts.limit),
    sort: opts.sort ?? (opts.q?.trim() ? "relevance" : "date_desc"),
  });
  if (opts.q?.trim()) params.set("q", opts.q.trim());
  addFilters(params, opts.filter);
  if (opts.filter?.similar_to != null) params.set("similar_to", String(opts.filter.similar_to));
  return apiJson<SearchResponse>(baseUrl, `/api/search?${params.toString()}`, {
    signal: opts.signal,
  });
}

export async function fetchDuplicates(
  baseUrl: string,
  clipThreshold = 0.96,
  maxHamming = 10
): Promise<DuplicatesResponse> {
  const params = new URLSearchParams({
    clip_threshold: String(clipThreshold),
    max_hamming: String(maxHamming),
  });
  return apiJson<DuplicatesResponse>(baseUrl, `/api/duplicates?${params.toString()}`);
}
