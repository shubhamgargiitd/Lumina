"""Large-library regressions using synthetic face vectors only."""

import numpy as np
from sklearn.cluster import DBSCAN

from backend.pipelines.faces import _cluster_unit_faces
from backend.services.identity_suggestions import ProfileEntry, ProfileIndexSnapshot, _rank_review_pairs


def test_blocked_clustering_matches_dbscan_with_bridges_noise_and_bursts():
    rng = np.random.default_rng(42)
    matrix = rng.standard_normal((2197, 128), dtype=np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix[500:900] = matrix[0]
    matrix[955:1100] = matrix[1]
    matrix[-1] = matrix[0] + matrix[1]
    matrix[-1] /= np.linalg.norm(matrix[-1])
    matrix[2000:2010] = matrix[321]
    expected = DBSCAN(eps=0.42, min_samples=2, metric="cosine").fit_predict(matrix)
    assert expected[0] == expected[1] == expected[-1] == 0
    assert expected[321] == 1 and expected[2] == -1
    np.testing.assert_array_equal(_cluster_unit_faces(matrix, 0.42, 2), expected)


def test_large_review_selects_named_target_and_excludes_shared_photos():
    profiles = {}
    vectors = np.eye(140, dtype=np.float32)
    for i in range(140):
        # The matching pair spans separate centroid blocks.
        vector = vectors[0 if i in (129, 135) else i]
        faces = [dict(id=j, photo_id=j, det_score=0.95, face_url=f"/face/{j}", thumbnail_url=None)
                 for j in (2 * i, 2 * i + 1)]
        profiles[i] = ProfileEntry(
            i, str(i), i == 129, None, 2, 2 if i == 129 else 10, None,
            np.stack([vector, vector]), faces, vector, len(vector),
        )
    snapshot = ProfileIndexSnapshot(1, "buffalo_s", profiles,
                                    {0: {135}, 135: {0, 129}, 129: {135}}, set(), {}, 0)
    pairs = _rank_review_pairs(snapshot)
    assert [(p["target_id"], p["candidate_id"]) for p in pairs] == [(129, 0)]
