from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.config import LocationsConfig
from backend.db import Database

logger = logging.getLogger(__name__)

EARTH_RADIUS_KM = 6371.0088


def _parse_iso(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        return dt
    return dt


def _format_date_range(start_dt: datetime, end_dt: datetime) -> str:
    if start_dt.date() == end_dt.date():
        return start_dt.strftime("%b %d, %Y")
    if start_dt.year == end_dt.year and start_dt.month == end_dt.month:
        return f"{start_dt.strftime('%b %d')}–{end_dt.strftime('%d, %Y')}"
    if start_dt.year == end_dt.year:
        return f"{start_dt.strftime('%b %d')} – {end_dt.strftime('%b %d, %Y')}"
    return f"{start_dt.strftime('%b %d, %Y')} – {end_dt.strftime('%b %d, %Y')}"


def _reverse_geocode_batch(
    centroids: List[Tuple[float, float]], mode: int = 1
) -> List[Dict[str, str]]:
    if not centroids:
        return []
    try:
        import reverse_geocoder as rg

        results = rg.search(centroids, mode=mode)
        return [dict(item) for item in results]
    except Exception as exc:
        logger.warning("Offline reverse_geocoder lookup failed: %s", exc)
        return [
            {
                "name": f"{lat:.2f}, {lon:.2f}",
                "admin1": "",
                "cc": "",
            }
            for lat, lon in centroids
        ]


def run_location_pipeline(
    db: Database,
    cfg: LocationsConfig,
) -> Dict[str, int]:
    """Clusters EXIF GPS coordinates with haversine DBSCAN, splits >48h gaps, and names via reverse_geocoder."""
    gps_photos = db.get_photos_with_gps()
    if not gps_photos:
        db.replace_trip_clusters([], [])
        return {"gps_photos": 0, "trips": 0}

    coords_deg = np.array(
        [[float(p["gps_lat"]), float(p["gps_lon"])] for p in gps_photos],
        dtype=np.float64,
    )
    coords_rad = np.radians(coords_deg)
    eps_rad = float(cfg.dbscan_eps_km) / EARTH_RADIUS_KM

    from sklearn.cluster import DBSCAN
    labels = DBSCAN(
        eps=eps_rad,
        min_samples=cfg.dbscan_min_samples,
        metric="haversine",
        algorithm="ball_tree",
    ).fit_predict(coords_rad)

    spatial_groups: Dict[int, List[Dict[str, Any]]] = {}
    for idx, lbl in enumerate(labels):
        if int(lbl) >= 0:
            spatial_groups.setdefault(int(lbl), []).append(gps_photos[idx])

    if not spatial_groups:
        db.replace_trip_clusters([], [])
        return {"gps_photos": len(gps_photos), "trips": 0}

    gap_limit = timedelta(hours=float(cfg.trip_gap_hours))
    trip_segments: List[List[Dict[str, Any]]] = []

    for group_photos in spatial_groups.values():
        sorted_group = sorted(
            group_photos, key=lambda p: _parse_iso(p["effective_at"])
        )
        current_seg: List[Dict[str, Any]] = [sorted_group[0]]
        prev_dt = _parse_iso(sorted_group[0]["effective_at"])

        for photo in sorted_group[1:]:
            curr_dt = _parse_iso(photo["effective_at"])
            if (curr_dt - prev_dt) > gap_limit:
                trip_segments.append(current_seg)
                current_seg = [photo]
            else:
                current_seg.append(photo)
            prev_dt = curr_dt

        trip_segments.append(current_seg)

    # Sort segments chronologically descending
    trip_segments.sort(
        key=lambda seg: _parse_iso(seg[0]["effective_at"]), reverse=True
    )

    centroids: List[Tuple[float, float]] = []
    for seg in trip_segments:
        mean_lat = float(np.mean([float(p["gps_lat"]) for p in seg]))
        mean_lon = float(np.mean([float(p["gps_lon"]) for p in seg]))
        centroids.append((mean_lat, mean_lon))

    geocoded = _reverse_geocode_batch(centroids, mode=cfg.reverse_geocoder_mode)
    named_trips = db.get_named_trip_photo_sets()

    trips_payload: List[Dict[str, Any]] = []
    assignments: List[Tuple[int, List[int]]] = []

    for idx, seg in enumerate(trip_segments):
        lat, lon = centroids[idx]
        geo = geocoded[idx] if idx < len(geocoded) else {}
        place_name = (geo.get("name") or "").strip() or f"{lat:.2f}, {lon:.2f}"
        admin1 = (geo.get("admin1") or "").strip()
        cc = (geo.get("cc") or "").strip()

        dts = [_parse_iso(p["effective_at"]) for p in seg]
        start_dt, end_dt = min(dts), max(dts)
        date_str = _format_date_range(start_dt, end_dt)

        location_label = f"{place_name}, {cc}" if cc else place_name
        auto_name = f"{location_label} · {date_str}"

        seg_photo_ids = {int(p["id"]) for p in seg}
        matched_user_name: Optional[str] = None
        best_overlap = 0.0
        for user_name, old_ids in named_trips:
            union_size = len(seg_photo_ids | old_ids)
            if union_size == 0:
                continue
            jaccard = len(seg_photo_ids & old_ids) / float(union_size)
            if jaccard >= 0.5 and jaccard > best_overlap:
                best_overlap = jaccard
                matched_user_name = user_name

        trips_payload.append(
            {
                "name": matched_user_name or auto_name,
                "is_user_named": matched_user_name is not None,
                "place_name": place_name,
                "admin1": admin1 or None,
                "country_code": cc or None,
                "center_lat": lat,
                "center_lon": lon,
                "start_at": start_dt.isoformat(),
                "end_at": end_dt.isoformat(),
                "photo_count": len(seg),
                "cover_photo_id": int(seg[0]["id"]),
            }
        )
        assignments.append((idx, [int(p["id"]) for p in seg]))

    db.replace_trip_clusters(trips_payload, assignments)
    return {"gps_photos": len(gps_photos), "trips": len(trips_payload)}
