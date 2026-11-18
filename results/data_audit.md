# Data audit

Export: `../data/gear-fork-v1/yolo`. 8269 image files, 3417 distinct uploaded file names (source photos).

## Images per split and source

| source | source photos | train | valid | test | files |
|---|---|---|---|---|---|
| Camera_601 | 2978 | 5411 | 1557 | 770 | 7738 |
| Screenshot | 59 | 105 | 25 | 15 | 145 |
| WIN | 137 | 94 | 31 | 12 | 137 |
| gear | 131 | 99 | 20 | 16 | 135 |
| Damaged-bevel-gear | 67 | 44 | 15 | 8 | 67 |
| Damaged-Helical-Gear | 43 | 33 | 4 | 6 | 43 |
| other | 2 | 3 | 1 | 0 | 4 |
| all | 3417 | 5789 | 1653 | 827 | 8269 |

## Boxes per class ID

| id | exported name | train | valid | test | boxes | images | boxes by source |
|---|---|---|---|---|---|---|---|
| 0 | `- collaborate with your team on computer vision projects` | 3 | 0 | 0 | 3 | 3 | Damaged-bevel-gear 3 |
| 1 | `- understand and search unstructured image data` | 6 | 2 | 1 | 9 | 8 | Damaged-bevel-gear 5, Damaged-Helical-Gear 4 |
| 2 | `- use active learning to improve your dataset over time` | 2 | 1 | 2 | 5 | 4 | Damaged-Helical-Gear 3, Damaged-bevel-gear 2 |
| 3 | `------------------------------` | 1883 | 540 | 284 | 2707 | 2663 | Camera_601 2566, Screenshot 94, WIN 30, Damaged-Helical-Gear 8, gear 5, Damaged-bevel-gear 4 |
| 4 | `Roboflow is an end-to-end computer vision platform that helps you` | 3 | 0 | 0 | 3 | 3 | Damaged-bevel-gear 3 |
| 5 | `gear defect - v3 2025-03-05 12-06pm` | 2401 | 676 | 331 | 3408 | 2862 | Camera_601 2618, gear 600, Screenshot 121, WIN 61, Damaged-bevel-gear 5, Damaged-Helical-Gear 3 |

## Images without boxes

|  | train | valid | test | all |
|---|---|---|---|---|
| no boxes | 1923 | 540 | 267 | 2730 |
| share | 0.3322 | 0.3267 | 0.3229 | 0.3301 |

By source: Camera_601 2554, Damaged-bevel-gear 48, WIN 46, Screenshot 43, Damaged-Helical-Gear 31, other 4, gear 4.

## Image sizes

640x640: 8006, 640x480: 138, 225x225: 12, 259x194: 11, 275x183: 10, 265x190: 4, 500x500: 4, 250x250: 3, and 69 other sizes.

## Box sizes

6135 boxes, measured in pixels of the exported images.

| percentile | 5 | 25 | 50 | 75 | 95 |
|---|---|---|---|---|---|
| box area / image area | 0.00074 | 0.00104 | 0.00231 | 0.00278 | 0.12727 |
| sqrt(box area), px | 17.4 | 20.6 | 30.7 | 33.8 | 162.6 |

Share of boxes with area under 32x32 px (COCO small): 0.5951. Under 96x96 px: 0.9087.

## Copies of the same source photo

The export has no augmentation, yet most uploaded file names occur three times with different geometry (rotated, flipped, sheared), so the uploaded images were already augmented copies.

| files per source photo | source photos |
|---|---|
| 1 | 989 |
| 2 | 4 |
| 3 | 2424 |

| splits holding copies of one photo | source photos |
|---|---|
| train | 1539 |
| train+valid | 910 |
| train+test | 394 |
| train+valid+test | 208 |
| valid | 205 |
| test | 111 |
| valid+test | 50 |

Source photos with copies in more than one split: 1562 of 3417.
Test files whose source photo also has a copy in train: 645 of 827 (0.7799).
Valid files whose source photo also has a copy in train: 1334 of 1653 (0.8070).

## Near-duplicates by perceptual hash

64-bit pHash per file; for each valid and test file, the Hamming distance to the nearest train file. The table counts files at or under each distance. pHash is not rotation-invariant, so it misses most of the copies counted in the previous section.

| nearest train file at distance <= | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|
| valid (n=1653) | 1067 | 1438 | 1536 | 1570 | 1588 | 1601 | 1608 | 1630 |
| valid, nearest train file is another photo | 1055 | 1418 | 1514 | 1548 | 1566 | 1577 | 1582 | 1602 |
| test (n=827) | 522 | 715 | 764 | 781 | 793 | 799 | 803 | 814 |
| test, nearest train file is another photo | 514 | 705 | 752 | 769 | 780 | 783 | 786 | 796 |

## Camera_601 frames over time

2978 source photos, time stamps 20180927143609 to 20180927144805, in 203 distinct seconds (up to 17 photos in one second).

## Figures

- `figures/box_size_hist.png`
- `figures/camera601_consecutive.jpg`
- `figures/camera601_timeline.jpg`
- `figures/class_0_crops.jpg`
- `figures/class_1_crops.jpg`
- `figures/class_2_crops.jpg`
- `figures/class_3_crops.jpg`
- `figures/class_4_crops.jpg`
- `figures/class_5_crops.jpg`
- `figures/copies_across_splits.jpg`
- `figures/other_sources.jpg`
- `figures/phash_nearest_hist.png`
- `figures/phash_pairs.jpg`
