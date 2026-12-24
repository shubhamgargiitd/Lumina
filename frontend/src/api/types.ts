export interface HardwareInfo {
  cuda_available: boolean;
  device_name: string;
  onnx_provider: string;
  onnx_available_providers: string[];
  fallback_reason: string | null;
}

export interface HealthResponse {
  hardware_pending?: boolean;
  status: string;
  version: string;
  db_ready: boolean;
  gpu_available: boolean;
  device_name: string;
  active_job: string | null;
  hardware?: HardwareInfo;
}

export interface StatsResponse {
  total_photos: number;
  total_folders: number;
  total_people: number;
  total_trips: number;
  total_categories: number;
  total_themes: number;
}

export interface FolderItem {
  id: number;
  path: string;
  added_at: string;
  last_scanned_at: string | null;
  status: string;
  photo_count: number;
}

export interface PhotoSummary {
  favorite?: boolean;
  stack_id?: string | null;
  stack_kind?: "exact" | "near_duplicate" | "similar_stack";
  stack_reason?: string | null;
  stack_size?: number;
  expanded?: boolean;
  id: number;
  folder_id: number;
  file_name: string;
  width: number | null;
  height: number | null;
  taken_at: string | null;
  effective_at: string;
  gps_lat: number | null;
  gps_lon: number | null;
  trip_cluster_id: number | null;
  scene_cluster_id: number | null;
  scene_category: string | null;
  thumbnail_url: string;
}

export interface PhotoListResponse {
  items: PhotoSummary[];
  total: number;
  stack_count: number;
  offset: number;
  limit: number;
}

export interface FaceDetection {
  id: number;
  bbox_x1: number;
  bbox_y1: number;
  bbox_x2: number;
  bbox_y2: number;
  det_score: number;
  person_cluster_id: number | null;
  person_name: string | null;
}

export interface CategoryScore {
  category_name: string;
  score: number;
}

export interface PhotoDetail {
  favorite?: boolean;
  id: number;
  folder_id: number;
  folder_path: string;
  file_path: string;
  file_name: string;
  file_size: number;
  sha256: string;
  width: number | null;
  height: number | null;
  taken_at: string | null;
  effective_at: string;
  camera_make: string | null;
  camera_model: string | null;
  lens_model: string | null;
  exif: Record<string, string | number | boolean>;
  gps_lat: number | null;
  gps_lon: number | null;
  trip_cluster_id: number | null;
  trip_name: string | null;
  scene_cluster_id: number | null;
  scene_theme_label: string | null;
  scene_category: string | null;
  scene_category_score: number | null;
  categories: CategoryScore[];
  faces: FaceDetection[];
  thumbnail_url: string;
  full_url: string;
}

export interface PersonCluster {
  id: number;
  name: string;
  is_user_named: boolean;
  avatar_url: string | null;
  face_count: number;
  photo_count: number;
  sample_face_urls?: string[];
}

export interface ReviewPairs {
  membership_version: number;
  items: {
    target_id: number;
    candidate_id: number;
    target_face: string;
    candidate_face: string;
  }[];
}

export interface UndoMergeInfo {
  merge_id: number;
  target_name: string;
  source_count: number;
  created_at: string;
}

export interface UndoAssignmentInfo {
  assignment_id: number;
  target_name: string;
  assigned_count: number;
  created_at: string;
}

export interface PeopleListResponse {
  items: PersonCluster[];
  unassigned_faces: number;
  membership_version?: number;
  can_undo_merge?: boolean;
  latest_merge?: UndoMergeInfo | null;
  can_undo_assignment?: boolean;
  latest_assignment?: UndoAssignmentInfo | null;
  unresolved_decisions?: number;
}

export interface MergeSampleFace {
  id: number;
  photo_id: number;
  det_score: number;
  face_url: string;
  thumbnail_url: string | null;
}

export interface MergeProfileSummary {
  id: number;
  name: string;
  is_user_named: boolean;
  avatar_url: string | null;
  face_count: number;
  photo_count: number;
  sample_faces: MergeSampleFace[];
}

export interface CoOccurringPhoto {
  photo_id: number;
  file_name: string;
  profile_names: string[];
}

export interface BatchMergePreviewResponse {
  target: MergeProfileSummary;
  sources: MergeProfileSummary[];
  distinct_photo_count: number;
  total_face_count: number;
  membership_version: number;
  co_occurring_photo_count: number;
  co_occurring_photos: CoOccurringPhoto[];
  rejected_pair_count: number;
  requires_extra_confirmation: boolean;
}

export interface BatchMergeResponse extends PersonCluster {
  membership_version: number;
  merge_id: number;
  merged_sources_count: number;
}

export interface UndoMergeResponse {
  status: string;
  undone_merge_id: number;
  restored_count: number;
  restored_profiles: PersonCluster[];
  membership_version: number;
  can_undo_merge: boolean;
}

export interface MatchCandidate {
  person_id: number;
  name: string;
  is_user_named: boolean;
  avatar_url: string | null;
  face_count: number;
  photo_count: number;
  similarity: number;
  peak_similarity: number;
  support_photos: number;
  reason: string;
  target_sample_faces: MergeSampleFace[];
  candidate_sample_faces: MergeSampleFace[];
}

export interface PersonSuggestionsResponse {
  person_id: number;
  person_name: string;
  membership_version: number;
  model_name: string;
  candidates: MatchCandidate[];
  dismissed_count: number;
  latency_ms: number;
  cache_memory_bytes: number;
}

export interface RejectSuggestionResponse {
  status: string;
  rejection_id: number;
  person_id: number;
  candidate_id: number;
  membership_version: number;
}

export interface DismissSuggestionResponse {
  status: string;
  person_id: number;
  candidate_id: number;
  membership_version: number;
}

export interface RestoreDismissedResponse {
  status: string;
  person_id: number;
  restored_count: number;
}

export interface PairRejectionItem {
  id: number;
  person_a_id: number | null;
  person_a_name: string;
  person_a_avatar_url: string | null;
  person_b_id: number | null;
  person_b_name: string;
  person_b_avatar_url: string | null;
  reason: string | null;
  created_at: string;
}

export interface RejectionsListResponse {
  items: PairRejectionItem[];
}

export interface DeleteRejectionResponse {
  status: string;
  rejection_id: number;
  membership_version: number;
}

export interface UnassignedFaceCandidate {
  face_id: number;
  photo_id: number;
  file_name: string;
  taken_at: string | null;
  effective_at: string;
  width: number | null;
  height: number | null;
  bbox_x1: number;
  bbox_y1: number;
  bbox_x2: number;
  bbox_y2: number;
  det_score: number;
  face_url: string;
  thumbnail_url: string | null;
  full_url: string;
  was_explicitly_removed: boolean;
  same_photo_as_target: boolean;
  is_rejected: boolean;
  is_dismissed: boolean;
  disabled_reason: string | null;
  similarity: number | null;
  peak_similarity: number | null;
  support_photos: number;
  competing_margin: number | null;
  uncertainty_note: string | null;
  reason: string | null;
  embedding_status: "verified" | "legacy_unverified" | "unavailable" | "incompatible" | string;
}

export interface UnassignedFacesResponse {
  membership_version: number;
  target: MergeProfileSummary | null;
  mode: "ranked" | "all" | string;
  scoring_mode: "centroid" | "multi_exemplar" | string;
  model_name: string;
  ranking_available: boolean;
  ranking_unavailable_reason: string | null;
  total: number;
  total_unassigned: number;
  offset: number;
  limit: number;
  abstained_count: number;
  rejected_count: number;
  dismissed_count: number;
  can_undo_assignment: boolean;
  latest_assignment: UndoAssignmentInfo | null;
  latency_ms: number;
  items: UnassignedFaceCandidate[];
}

export interface SelectedFacePreview {
  face_id: number;
  photo_id: number;
  file_name: string;
  face_url: string;
  thumbnail_url: string | null;
}

export interface FaceAssignmentPreviewResponse {
  target: MergeProfileSummary;
  selected_faces: SelectedFacePreview[];
  current_photo_count: number;
  new_distinct_photo_count: number;
  added_photo_count: number;
  selected_face_count: number;
  membership_version: number;
}

export interface FaceAssignmentResponse extends PersonCluster {
  membership_version: number;
  assignment_id: number;
  assigned_count: number;
}

export interface UndoFaceAssignmentResponse {
  status: string;
  undone_assignment_id: number;
  unassigned_count: number;
  target_person: PersonCluster | null;
  membership_version: number;
  can_undo_assignment: boolean;
}

export interface RejectUnassignedFaceResponse {
  status: string;
  rejection_id: number;
  person_id: number;
  face_id: number;
  membership_version: number;
}

export interface DismissUnassignedFaceResponse {
  status: string;
  person_id: number;
  face_id: number;
  membership_version: number;
}

export interface FaceRejectionItem {
  id: number;
  face_id: number;
  photo_id: number;
  file_name: string;
  face_url: string;
  thumbnail_url: string | null;
  reason: string | null;
  created_at: string;
}

export interface FaceRejectionsListResponse {
  items: FaceRejectionItem[];
}

export interface DeleteFaceRejectionResponse {
  status: string;
  rejection_id: number;
  person_id: number;
  membership_version: number;
}

export interface StackMemberItem {
  photo_id: number;
  file_name: string;
  effective_at: string;
  score: number;
  thumbnail_url: string;
  is_cover: boolean;
}

export interface StackDetailsResponse {
  stack_id: string;
  kind: string;
  reason: string;
  cover_photo_id: number;
  expanded: boolean;
  can_undo_correction: boolean;
  members: StackMemberItem[];
}

export interface StackActionResponse {
  status: string;
  can_undo_correction: boolean;
  stack_id?: string | null;
  removed_photo_id?: number | null;
  split_stack_id?: string | null;
  member_count?: number | null;
  undone_sequence?: number | null;
  suggestion_id?: number | null;
  queued?: boolean;
  job_id?: string | null;
}

export interface StackReviewSuggestion {
  id: number;
  left_photo_id: number;
  right_photo_id: number;
  left_file_name: string;
  right_file_name: string;
  left_thumbnail_url: string;
  right_thumbnail_url: string;
  group_type: string;
  confidence: number;
  reason: string;
}

export interface StackReviewListResponse {
  can_undo_correction: boolean;
  items: StackReviewSuggestion[];
}

export interface CoverCandidateScore {
  photo_id: number;
  file_name: string;
  thumbnail_url: string;
  scorer_version: string;
  total_score: number;
  sharpness: number;
  subject_detail: number | null;
  exposure_score: number;
  resolution_score: number;
  noise_penalty: number;
  eye_bonus: number;
  face_count: number;
  eyes_open_count: number;
  eyes_closed_count: number;
  reasons: string[];
  is_recommended_cover: boolean;
  is_pinned_cover: boolean;
}

export interface StackCoversCompareResponse {
  stack_id: string;
  scorer_version: string;
  has_manual_override: boolean;
  recommended_photo_id: number | null;
  pinned_photo_id: number | null;
  items: CoverCandidateScore[];
}

export interface TripCluster {
  id: number;
  name: string;
  is_user_named: boolean;
  place_name: string | null;
  admin1: string | null;
  country_code: string | null;
  center_lat: number;
  center_lon: number;
  start_at: string | null;
  end_at: string | null;
  photo_count: number;
  cover_photo_id: number | null;
  cover_thumbnail_url: string | null;
}

export interface CategorySummary {
  name: string;
  photo_count: number;
  cover_photo_id: number | null;
  cover_thumbnail_url: string | null;
}

export interface SceneCluster {
  id: number;
  label: string;
  source: string;
  photo_count: number;
  cover_photo_id: number | null;
  cover_thumbnail_url: string | null;
}

export interface CategoriesResponse {
  zero_shot: CategorySummary[];
  themes: SceneCluster[];
}

export interface ProgressStats {
  new_photos: number;
  skipped_photos: number;
  removed_photos: number;
  errors: number;
  faces_detected: number;
}

export interface ProgressEventPayload {
  job_id: string | null;
  state: "idle" | "running" | "complete" | "error";
  stage: string;
  message: string;
  current: number;
  total: number;
  percent: number;
  stats: ProgressStats;
  timestamp: string;
}

export type NavTab = "photos" | "people" | "trips" | "categories" | "duplicates";

export interface Album {
  id: number;
  name: string;
  photo_count: number;
  cover_photo_id: number | null;
}

export interface Library {
  albums: Album[];
  favorite_count: number;
}

export interface MembershipResult {
  changed_ids: number[];
}

export type SearchMode = "description" | "filename";
export type Density = "compact" | "comfortable" | "large";

export interface PhotoFilter {
  favorite?: boolean;
  album_id?: number;
  unfiled?: boolean;
  has_gps?: boolean;
  has_faces?: boolean;
  orientation?: "portrait" | "landscape" | "square";
  filename?: string;
  camera?: string;
  similar_to?: number;
  folder_id?: number;
  person_id?: number;
  trip_id?: number;
  category?: string;
  scene_cluster_id?: number;
  date_from?: string;
  date_to?: string;
  label?: string;
}

export interface PersonFaceItem {
  id: number;
  photo_id: number;
  bbox_x1: number;
  bbox_y1: number;
  bbox_x2: number;
  bbox_y2: number;
  det_score: number;
  face_url?: string | null;
  thumbnail_url: string | null;
}

export interface PersonFacesResponse {
  person_id: number;
  faces: PersonFaceItem[];
}

export type FaceModel = "buffalo_s" | "buffalo_l";

export interface SettingsPayload {
  face_model_options?: { locked: boolean; installed: FaceModel[] };
  watcher_enabled: boolean;
  prefer_gpu: boolean;
  faces: {
    model_name: FaceModel;
    det_thresh: number;
    dbscan_eps: number;
    dbscan_min_samples: number;
  };
  scenes: {
    batch_size_gpu: number;
    zero_shot_threshold: number;
    hdbscan_min_cluster_size: number;
  };
  locations: {
    dbscan_eps_km: number;
    trip_gap_hours: number;
  };
}

export interface TriggerReclusterResponse {
  job_id: string;
  status: string;
}

export interface SearchPhotoItem extends PhotoSummary {
  score?: number | null;
}

export interface SearchResponse {
  items: SearchPhotoItem[];
  total: number;
  offset: number;
  limit: number;
  query: string | null;
}

export interface DuplicatePhotoItem {
  favorite?: boolean;
  id: number;
  folder_id: number;
  file_name: string;
  file_path: string;
  file_size: number;
  width: number | null;
  height: number | null;
  effective_at: string;
  thumbnail_url: string;
  clip_similarity: number;
  hamming_distance: number;
}

export interface DuplicateGroup {
  group_id: number;
  stack_id?: string | null;
  kind?: "exact" | "near_duplicate" | string;
  reason?: string | null;
  max_clip_similarity: number;
  min_hamming_distance: number;
  photos: DuplicatePhotoItem[];
}

export interface DuplicatesResponse {
  groups: DuplicateGroup[];
  total_groups: number;
  total_duplicate_photos: number;
  suggestions?: StackReviewSuggestion[];
}

export interface CacheStatsResponse {
  cache_db_path: string;
  schema_version: number;
  tracked_payload_bytes: number;
  disk_bytes: number;
  max_cache_bytes: number;
  corruption_recoveries: number;
  entries: Record<string, number>;
}

export interface CacheRebuildResponse {
  cleared: boolean;
  manual_decisions_preserved: boolean;
  job_id: string | null;
  stats: CacheStatsResponse;
}
