# Photo grouping acceptance suite

See the [recorded results](results/README.md) for measured accuracy, review counts
and limitations.

The benchmark runs the standalone CLI twice in separate Python processes with different
hash seeds and fresh SQLite databases. Both runs recompute embeddings and verify local
geometry. A Python audit hook blocks socket connections, datagram sends and address
resolution in the grouping subprocess.
The engine receives the photo directory and local weights. It has no input for benchmark
labels, previously cached decisions or manual overrides in these fresh databases.
After inference the harness reads the SQLite predictions and compares them to the labels.

## Reproduce the run

From the repository root use Python 3.12 and install [the dependencies](requirements.txt).
The repository's existing backend environment can run the engine and the benchmark on
prepared data. RAW development additionally needs rawpy and tifffile.

### Check a prepared collection

The full-suite command checks that the five source sets have disjoint photo
hashes and that the combined set has exactly the expected files and labels.
Without `--weights` it audits the saved results and never starts model inference.
This checkout stores prepared data and the corresponding databases under
`data/grouping`.

```powershell
$py = ".\backend\.venv\Scripts\python.exe"
& $py -m grouping_benchmark.suite data/grouping data/grouping/verified
```

To perform fresh inference, choose a new results directory and supply local
weights. Rerunning this command verifies completed suites before reusing them.
If interrupted, run it again with the same arguments. Each incomplete suite
restarts from its first pass. The interrupted attempt remains in a separate
`.partial` directory. The completed directory appears only after both passes
and the evidence audit succeed. Results from a different device or engine
revision need a fresh directory.

```powershell
& $py -m grouping_benchmark.suite data/grouping data/grouping/recheck-all --weights data/grouping/weights --device cuda
if ($LASTEXITCODE -ne 0) { throw "Grouping acceptance failed" }
```

### Prepare a new collection

```powershell
$py = ".\backend\.venv\Scripts\python.exe"
& $py -m grouping_benchmark.fetch_models data/grouping/weights
& $py -m grouping_benchmark.prepare data/grouping/downloads data/grouping/dev-suite --split dev --download
& $py -m grouping_benchmark.prepare data/grouping/downloads data/grouping/test-suite --split test --download
& $py -m grouping_benchmark.prepare data/grouping/downloads data/grouping/validation-suite --split validation --download
& $py -m grouping_benchmark.prepare data/grouping/downloads data/grouping/holdout-suite --split holdout --download
& $py -m grouping_benchmark.prepare data/grouping/downloads data/grouping/independent-suite --split independent --download
& $py -m grouping_benchmark.prepare data/grouping/downloads data/grouping/combined-suite --split combined
```

The setup commands above need network access only for missing files. For an offline
setup copy the weights and the prepared dataset directories, or remove `--download`
when regenerating from already cached sources. Downloads are verified against pinned
SHA-256 checksums. If the dataset host rate-limits a request, wait for its limit to
reset and repeat preparation with the same cache. Use a new destination when preparing
a dataset. Existing fixtures are never overwritten.

### Check individual suites

Run the acceptance check with a fresh result directory. The second argument cannot
point inside the dataset.

```powershell
& $py -m grouping_benchmark data/grouping/test-suite data/grouping/recheck --weights data/grouping/weights --device cuda
if ($LASTEXITCODE -ne 0) { throw "Grouping benchmark failed" }
& $py -m grouping_benchmark data/grouping/validation-suite data/grouping/recheck-validation --weights data/grouping/weights --device cuda
if ($LASTEXITCODE -ne 0) { throw "Validation failed" }
& $py -m grouping_benchmark data/grouping/holdout-suite data/grouping/recheck-holdout --weights data/grouping/weights --device cuda
if ($LASTEXITCODE -ne 0) { throw "Stationary burst regression failed" }
& $py -m grouping_benchmark data/grouping/independent-suite data/grouping/recheck-independent --weights data/grouping/weights --device cuda
if ($LASTEXITCODE -ne 0) { throw "Independent evaluation failed" }
```

Use `--device cpu` for CPU evaluation. Replacing `test-suite` with `dev-suite` runs the
development split. Changing thresholds after inspecting the held-out set turns it into
development data. Keep an independent split for any subsequent model selection.

To test candidate competition in a single library, regenerate the same 949 files
from the test and validation sets in one directory. This adds 220,458 possible cross-set
pairs to retrieval. The combined run reuses the same labels and contributes no
additional independent examples. The development images stay separate.

```powershell
& $py -m grouping_benchmark data/grouping/combined-suite data/grouping/recheck-combined --weights data/grouping/weights --device cuda
if ($LASTEXITCODE -ne 0) { throw "Combined benchmark failed" }
```

To check corrections with a smaller workload, run the following offline CLI test.
It uses eight disposable copies from the development set, verifies the original
predictions, splits an exact pair and merges a stack with an unrelated image. It
checks the overrides after two fresh process launches and verifies all source
checksums. These manual decisions never enter the accuracy benchmark.

```powershell
& $py -m grouping_benchmark.check_overrides data/grouping/dev-suite --weights data/grouping/weights --device cpu
```

Each output directory contains two SQLite snapshots, an error list for each run and
a JSON report with counts, accuracy, file checks, source and output signatures and
elapsed times. The benchmark replays every stored decision before declaring success.
Mismatched input checksums, invalid labels, inference errors and missed targets lead
to a nonzero exit. If a source changes during inference, the harness stops and writes
the changed paths. It never tries to repair a fixture in place.

## Verify existing results without loading the models

To check a reported pass against the current engine and fixtures, point the verifier
at the dataset and a complete results directory. It reads both SQLite snapshots and
both error lists, checks input hashes and model identifiers, replays decisions and
recomputes the scores and output signatures. A disagreement returns a nonzero exit.

```powershell
& $py -m grouping_benchmark.verify data/grouping/test-suite data/grouping/recheck
& $py -m grouping_benchmark.verify data/grouping/validation-suite data/grouping/recheck-validation
& $py -m grouping_benchmark.verify data/grouping/holdout-suite data/grouping/recheck-holdout
& $py -m grouping_benchmark.verify data/grouping/independent-suite data/grouping/recheck-independent
& $py -m grouping_benchmark.verify data/grouping/combined-suite data/grouping/recheck-combined
```

The output also counts positive and negative pairs in the review queue. The positive
breakdown uses the ground-truth relationship, even if a different type was suggested.
The benchmark's hard-negative denominator covers every labeled hard pair.
`hard_negatives_with_evidence` counts only those that reached pair verification.

To check a saved database independently, run the following audit. It checks SQLite
integrity and foreign keys, replays each candidate from its recorded measurements,
reconstructs all cliques and verifies every accepted edge. Use the same rule version
that produced the database.

```powershell
& $py -m grouping_benchmark.audit data/grouping/test-suite data/grouping/recheck/run-1.sqlite
```

## Where the labels come from

[The pinned source manifest](sources.json) contains the image IDs, published sequence
information, source timestamps and SHA-256 values. The original datasets, rendered
fixtures, weights and databases live under the ignored runtime data directory.
The five source sets use disjoint HDR+ ID prefixes, camera locations and rail frame
IDs. The test and validation sets became regression data after investigating
missing edit edges, borderline bursts and isolated false matches. The set named
`holdout` exposed a problem with stationary bursts and is now a regression set
for pixel verification. The engine rules were frozen before evaluating the
`independent` set. The combined dataset is the union of test and validation only.

| Set | Development | Test | Validation | Holdout | Independent |
|---|---:|---:|---:|---:|---:|
| Files | 160 | 543 | 406 | 426 | 407 |
| Exact pairs | 12 | 44 | 32 | 24 | 24 |
| Edited pairs excluding exact copies | 324 | 1,188 | 864 | 648 | 648 |
| Real phone bursts | 4 | 12 | 10 | 7 | 1 |
| Real camera-trap sequences | 12 | 36 | 30 | 48 | 60 |
| All within-burst pairs | 48 | 142 | 116 | 249 | 183 |
| Same site on different dates | 108 | 324 | 270 | 432 | 540 |
| Same railway viewpoint on different trips | 24 | 72 | 48 | 72 | 48 |

* [HDR+ Burst Photography Dataset](https://www.hdrplusdata.org/dataset.html),
  Hasinoff et al., *Burst photography for high dynamic range and low-light imaging on
  mobile cameras*, 2016. The source is published under CC BY-SA. For each selected
  phone burst the preparation code develops the pinned DNGs. It takes the capture
  timestamp from the DNG when available and falls back to the published capture ID.
  Each phone burst in `holdout` uses six exposures. Other splits use two or three.
  Disjoint HDR+ gallery photos seed the first three sets' edit families. Each family
  contains one image, one byte copy and six edits
  consisting of a crop, warm colour shift, quality-53 re-encode, half-size resize,
  90-degree rotation and 6.5-degree rotation. Some edits intentionally lack EXIF.
* [Kodak Lossless True Color Image Suite](https://r0k.us/graphics/kodak/), hosted
  by Rich Franzen. All 24 source images provide the holdout edit families. The
  generator uses the same perturbations and leaves capture times absent throughout
  these families.
* [Caltech Camera Traps](https://lila.science/datasets/caltech-camera-traps), Sara Beery,
  Grant Van Horn and Pietro Perona, *Recognition in Terra Incognita*, ECCV 2018.
  The source uses the permissive Community Data License Agreement. Sequences are
  three-frame daytime captures with an animal label in at least one frame. Each
  site contributes three sequences on different dates. Published capture times are
  copied into the fixture EXIF. Every pair spanning two of those sequences at a site
  is a hard negative. In the independent set, 20 camera sites supply bursts and 24
  separate sites each supply one edit source. No source image or site contributes
  to both tasks. The same six editing operations are applied to each source.
* [Nordland, Olid et al. partition](https://huggingface.co/datasets/fansel/nordland),
  from [NRK's Nordlandsbanen recordings](https://nrkbeta.no/2013/01/15/nordlandsbanen-minute-by-minute-season-by-season/).
  Credits to Daniel Olid, José M. Fácil and Javier Civera for the partition.
  The same frame index from four seasonal traversals supplies six hard negatives
  per viewpoint. No dates or trip labels are provided to the engine for these images.

Derived images are resized to at most 960 pixels on the long edge and rendered as
JPEGs. Review the original dataset terms before redistributing the fixtures.
These data measure specific real sequences and controlled edits. Pair counts within
a family are correlated. The results cannot estimate the error rate on every library,
especially for textureless scenes, large occlusions, heavy edits or incorrect EXIF.

## Evaluate another collection

A dataset is a directory with a `photos/` subtree and an adjacent `truth.json`.
Paths are relative to `photos/`, with forward slashes. The inventory must contain
the full SHA-256 of every file. Replace the sample digest placeholders with actual
hex digests. Use `grouping_benchmark.__main__.snapshot(Path("photos"))` to obtain
the inventory. Every supported file must be present in the inventory.

```json
{
  "split": "external",
  "files": {
    "a.jpg": "<sha-of-a>", "copy.jpg": "<sha-of-a>", "edit.jpg": "<sha-of-edit>",
    "shot1.jpg": "<sha-of-1>", "shot2.jpg": "<sha-of-2>", "later.jpg": "<sha-of-later>"
  },
  "exact": [["a.jpg", "copy.jpg"]],
  "near_duplicate": [["a.jpg", "copy.jpg", "edit.jpg"]],
  "similar_stack": [["shot1.jpg", "shot2.jpg"]],
  "hard_negatives": [["shot1.jpg", "later.jpg"], ["shot2.jpg", "later.jpg"]]
}
```

All other pairs are negatives, so supply exhaustive group labels. A member can
belong to at most one group per tier. Labels must include positives for all three
tiers, nonempty hard negatives and every byte-identical pair.

## Scoring rules

Every accepted group expands to **all unordered member pairs**, including pairs that
would be missed by scoring only adjacent members. The strongest label wins for nested
groups, in order of exact, edit, then stack. A wrong type counts as a false positive for
the predicted class and a miss for the true class. A review suggestion earns no credit.
An empty set of predictions has zero precision and zero recall. The hard-negative
denominator counts distinct labeled hard pairs. A merge in any tier fails that gate.

The additional `before_clustering` gate checks each retrieved candidate's decision
in isolation. An automatic match between two unrelated photos fails the run even
if the final all-pairs clustering rule keeps the photos apart. This catches cases
where removing a third image could expose a false merge. It applies to measured
candidates. Unexamined pairs have no measured decision.

| Gate | Minimum precision | Minimum recall |
|---|---:|---:|
| Exact | 100% | 100% |
| Near duplicate | 99.5% | 95% |
| Similar stack | 97% | 90% |

Both runs must meet all three limits with zero hard-negative merges. The harness
checks the full path-to-SHA-256 map before the first run and after each process.
The determinism signature covers ordered photo rows, groups including confidence and
review status, and every candidate's evidence. It excludes wall-clock times, SQLite
page layout and WAL bookkeeping. Exact agreement is required on the same runtime
and device. CPU versus GPU bitwise identity is not assumed.
