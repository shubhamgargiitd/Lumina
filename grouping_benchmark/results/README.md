# Grouping benchmark results

These measurements were made on 14 December 2026 with an NVIDIA GeForce RTX 2050
in FP32. Each linked report contains two runs with different Python hash seeds,
fresh databases and full recomputation of embeddings and local matches. All input
checksums, group memberships, review suggestions, confidence scores and pair
evidence matched across the two runs of each set.

| Suite | Exact pairs | Edit pairs | Burst pairs | Hard negatives merged |
|---|---:|---:|---:|---:|
| [Independent, 407 files](independent.json) | 24/24 | 634/648 | 169/183 | 0/588 |
| [Combined library, 949 files](combined.json) | 76/76 | 2,028/2,052 | 252/258 | 0/714 |
| [Stationary bursts, 426 files](holdout.json) | 24/24 | 648/648 | 237/249 | 0/504 |
| [Test, 543 files](test.json) | 44/44 | 1,176/1,188 | 140/142 | 0/396 |
| [Validation, 406 files](validation.json) | 32/32 | 852/864 | 112/116 | 0/318 |
| [Development, 160 files](dev.json) | 12/12 | 324/324 | 48/48 | 0/132 |

Fractions in the first three columns count correct automatically grouped pairs
out of all labeled positives in that tier. Precision was 100% in each tier.
Each suite also passed a check for unrelated pairs that would merge on their
own before clustering. On the independent set, recall was 100% for exact
copies, 97.84% for edits and 92.35% for bursts. In the combined run, recall
was 100%, 98.83% and 97.67%, respectively.

The combined library contains the same images as test and validation together.
In both repetitions all 242 accepted groups retained their members and scores
when the two libraries were pooled. Counting the combined and component sets
together would double-count their photographs.

Across test, validation, stationary bursts and the independent set, there were
1,782 files and no false merges among 1,806 labeled hard negatives. These totals
exclude development data, repeated runs and the pooled run. Only the 407-file
independent set was held back throughout rule development.

## What went to review

| Suite | Review pairs | True edits | True burst pairs | Unrelated pairs |
|---|---:|---:|---:|---:|
| Independent | 87 | 14 | 13 | 60 |
| Combined library | 396 | 24 | 6 | 366 |
| Stationary bursts | 69 | 0 | 12 | 57 |
| Test | 204 | 12 | 2 | 190 |
| Validation | 92 | 12 | 4 | 76 |
| Development | 8 | 0 | 0 | 8 |

Review suggestions earn no recall credit. The breakdown uses the label for each
pair, which can differ from the suggested type. On the independent set, 27 of 28
missed pairs were suggested. One burst pair had a DINOv2 similarity of 0.431,
below the registered burst review floor of 0.45. Repeated views with missing dates
account for much of this workload. In the combined set, 292 of the 366 unrelated
suggestions paired rail images. Reviewing a suggestion is optional and has no
effect on the accepted partition unless a user saves a correction.

## Interpretation

The first combined run exposed 18 unrelated candidate pairs that passed the
individual test but were blocked by the other members of their groups. Running
two photos from different cameras alone reproduced a false merge. Their 127
matching keypoints covered just 1.68% of the image. Requiring stronger visual
agreement for weak spatial matches put all 18 pairs in review. Two genuine
burst pairs also went to review.

The suite named `holdout` exposed 20 pairs of separate exposures misclassified
as edits. Requiring direct pixel evidence on an unchanged grid corrected all
20. This makes the 426-photo set regression data. The independent set was
selected after this change, with the automatic rules fixed. It includes
one real phone burst and 60 camera-trap bursts. The latter dominate the
independent burst score.

The hard negatives cover repeated visits to the same sites and seasonal rail
journeys. The real bursts have two to six frames. Longer handheld bursts,
repeated portraits and unreliable clocks warrant further labeled testing.
Pairs from the same family are correlated. A zero observed error count cannot
guarantee zero errors on another library.

See the [benchmark guide](../README.md) to reproduce these runs, verify the saved
databases without loading the models or evaluate your own ground truth.
