# Offline photo grouping

For the desktop app, see [Stacks and duplicates](DESKTOP.md#stacks-and-duplicates). This guide covers the standalone command-line tool.

Run the engine from the repository root with Python 3.12. It has no dependency on the
gallery API, the application database, or the desktop shell. The inputs are a photo
directory and a directory with two local model files. The only output is a dedicated
SQLite database and its SQLite sidecars. Keep the database outside the input tree.

## Setup

The examples use the backend environment created by [source setup](../README.md#restore-on-windows-x64).
For a separate installation, create a Python 3.12 environment and install
[lumina_grouping/requirements.txt](../lumina_grouping/requirements.txt).
For fixture generation and tests use
[grouping_benchmark/requirements.txt](../grouping_benchmark/requirements.txt), which includes
the engine requirements. Choose a matching pair of PyTorch and torchvision wheels for
the machine. The engine can run on CPU.

The following optional setup command downloads the two pinned FP32 checkpoints, about
1.59 GB combined. It verifies each SHA-256 against [weights.py](../lumina_grouping/weights.py).
You can also copy a verified weights directory to an offline machine.

```powershell
$py = ".\backend\.venv\Scripts\python.exe"
& $py -m grouping_benchmark.fetch_models data/grouping/weights
```

The engine loads [DINOv2 ViT-L/14](https://huggingface.co/timm/vit_large_patch14_dinov2.lvd142m)
and the [SigLIP B/16 vision tower](https://huggingface.co/timm/vit_base_patch16_siglip_224.webli)
from safetensors. Model lookup never calls a hub. A missing or mismatched checkpoint
fails the run if visual analysis is required. If there is only one distinct decodable
image, binary grouping works without model files.

## Run on a library

```powershell
& $py -m lumina_grouping run "C:\Example\Pictures" data/grouping/library.sqlite --weights data/grouping/weights --device cpu
```

Use `--device cuda` for an NVIDIA CUDA installation. Both devices use FP32 inference.
The command never changes the originals. It hashes the files again before publishing.
All current predictions are replaced in one transaction. An interrupted rerun leaves the
last published predictions available. Use one database per library.

Optional inputs include `--top-k 24` for broader retrieval (default 12) and
`--trips trips.json` for known trip boundaries. A trip file is a JSON object mapping
relative paths with forward slashes to strings, for example
`{"weekend/a.jpg":"visit-1","weekend/b.jpg":"visit-2"}`.
Two known and different trips veto automatic visual matches, including same-day visits.
Without labels the engine uses capture times, not inferred travel itineraries.

You can also call the library directly.

```python
from pathlib import Path
from lumina_grouping import group_library

groups = group_library(Path("photos"), Path("out/groups.sqlite"),
                       Path("data/grouping/weights"), device="cpu")
for group in groups:
    print(group.status, group.group_type, group.member_ids)
```

<details>
<summary>How the engine decides which photos to group</summary>


1. Full-file SHA-256 establishes binary identity, even for unreadable image bytes.
   A photo ID combines its relative path and content hash. Copies at different paths
   have distinct IDs. Replacing a file at the same path cannot inherit its old override.
2. Each distinct decodable file gets a DINOv2 embedding combining the global token and
   mean patch features, a SigLIP embedding, and perceptual hashes at four orientations.
   Candidate pairs are the union of directed DINO top-K neighbours, close pHashes and
   pairs within the time window. If two independently verified edits share a source,
   the engine also retrieves any missing pair between those edits for full verification.
   Similar hashes or a shared neighbour alone never trigger a merge.
3. Every candidate with two images goes through SIFT ratio matching, a RANSAC
   homography, a restricted similarity transform and checks of spatial coverage and
   aligned detail. Small shifts of the pixel grid help distinguish a fresh exposure
   from a re-encode or filter. A displacement supported by hundreds of well-spread
   keypoints is stronger evidence than the same shift with a noisy fit. The motion
   score is `grid_drift * sqrt(coverage * inlier_match_count) / max(0.025, median_error)`.
   Conflicting capture instants block edit classification. When the two images
   share a pixel grid, a stationary burst can pass all of the spatial checks.
   The [pixel verifier](../lumina_grouping/photometry.py) also requires identical
   decoded pixels, a reproducible JPEG conversion or a consistent colour change.
   It tests JPEG quantization and chroma sampling in memory. It never writes a
   trial conversion to either input.
4. A stack needs both visual signals, compatible EXIF capture times, the same local
   calendar day and no known trip conflict. Within 60 seconds the default visual floors
   are 0.80 on both models with broad keypoint support. Support needs at least 16
   inliers, 40% of tentative matches and 13% spatial coverage. This prevents a shared
   timestamp strip from standing in for the whole scene. With weaker geometry both
   visual scores must reach 0.90. Bursts within five seconds can tolerate a lower
   DINO score only with stronger semantic similarity and substantial geometric support.
   A registered burst just below either visual floor goes to review even when its
   DINO score is below the ordinary stack's review range. The thresholds are in
   [rules.py](../lumina_grouping/rules.py) and each database.
   Missing or incompatible timestamps never authorize automatic stacking. There is no
   filesystem modification-time fallback.
5. Each join requires all cross-pairs to pass. Missing pairs veto the join. A strong A–B
   and B–C cannot pull A and C together without their own evidence. Uncertain pairs
   and conflicting positive edges are separate two-member review suggestions.

Input extensions are listed in [catalog.py](../lumina_grouping/catalog.py). EXIF orientation
is applied in memory. The first image of a multi-frame container is used. The scanner
skips symbolic links and directory junctions. It records decoder errors in `photos.error`.
A read error that prevents hashing aborts the scan. The benchmark's DNG conversion is a
fixture preparation step. The engine itself expects ordinary decoded photo formats.

</details>

## Inspect evidence and make corrections

```sql
SELECT group_id, group_type, status, origin, confidence, member_ids
FROM groups ORDER BY group_id;

SELECT gm.group_id, p.id, p.path FROM group_members gm
JOIN photos p ON p.id=gm.photo_id ORDER BY gm.group_id, p.path;

SELECT group_id, group_type, status, origin, left_id, right_id, sha256_match,
       dino_cosine, siglip_cosine, inlier_match_count, time_delta_sec,
       pixel_mae, colour_delta, colour_residual, jpeg_residual,
       match_type, confidence, reason, resolution
FROM group_evidence ORDER BY group_id, left_id, right_id;

SELECT * FROM user_overrides ORDER BY sequence;
SELECT * FROM run ORDER BY key;
```

To inspect the review queue using the source filenames, run this query in the
output database. It lists pairs that would have matched on their own first, so
you can see which larger groups the all-pairs rule kept apart.

```sql
SELECT a.path AS first_photo, b.path AS second_photo, e.group_type,
       e.resolution, e.dino_cosine, e.siglip_cosine,
       e.inlier_match_count, e.time_delta_sec
FROM group_evidence AS e
JOIN photos AS a ON a.id = e.left_id
JOIN photos AS b ON b.id = e.right_id
WHERE e.status = 'needs_review'
ORDER BY (e.decision = 'auto_grouped') DESC, e.confidence DESC, e.group_id;
```

Only `groups.status='auto_grouped'` represents accepted membership. Review rows
never change the partition. The stronger group is retained inside a weaker one, so an
exact pair may also belong to a larger edit family. The strongest relationship wins
when scoring an individual pair. The underlying `pair_evidence` table includes
rejected candidates. Its decision is the local prediction before clique checks and
manual constraints. An uncomputed signal is NULL. Binary matches always have
`match_type='binary'` and confidence 1.0. Other scores indicate evidence strength
and are not calibrated probabilities.

For photographs on the same pixel grid, `pixel_mae` is the mean absolute error
between RGB values. `jpeg_residual` is the fraction of this error left after
repeating the JPEG conversion in the better of the two directions. A value of
zero means the conversion reproduced every decoded pixel. `colour_delta` is the
mean difference between downsampled RGB images. `colour_residual` is the larger
of the two ratios left after fitting a global affine colour transform in each
direction. A JPEG or colour fit must reduce the corresponding error by at least
half. Colour changes must also average at least three levels on an 8-bit scale.
Schema version 2 adds these measurements to existing grouping databases. Earlier
measurements remain available and user corrections survive the upgrade.

```powershell
& $py -m lumina_grouping split_pair data/grouping/library.sqlite "day1/a.jpg" "day1/b.jpg"
& $py -m lumina_grouping merge_groups data/grouping/library.sqlite "day2/c.jpg" "day2/d.jpg" --type similar_stack
```

Run the original grouping command again after saving corrections. A split takes two
relative paths or photo IDs. A merge takes two or more paths, photo IDs or group IDs.
The merge stores the current member IDs, so future changes in automatic groups do not
change the target. The accepted result has `origin='user'`, NULL group confidence
and the original algorithmic evidence. A human merge may intentionally cross the visual
or date boundaries. The allowed manual types are `near_duplicate` and `similar_stack`.

The ordered log survives reruns. Overlapping explicit merges combine their members.
A later split releases its second endpoint from a forced group containing both and
blocks that pair. A later explicit merge containing the pair clears that veto.
Temporarily absent members remain in the log. Moving or renaming an original changes
its ID. Keep the SQLite database private because it contains paths and capture times.

## Accuracy benchmark

See [the benchmark guide](../grouping_benchmark/README.md) for data preparation, scoring,
reproduction and labels for a separate collection. The [recorded results](../grouping_benchmark/results/README.md)
include the number of suggestions requiring review. The first command runs the
fast local tests. The second rechecks all prepared benchmark databases and source
photos without loading the neural networks.

```powershell
& $py -m pytest grouping_tests -q --capture=sys
& $py -m grouping_benchmark.suite data/grouping data/grouping/verified
```

This is an accuracy-first standalone engine. It recomputes descriptors and scans
all embedding similarities on each run, retaining only candidate pairs. Dense bursts,
large sets of identical images and many hash collisions can create quadratic work or
output. No throughput or universal accuracy guarantee is implied by the fixture results.
