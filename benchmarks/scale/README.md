# Sokol OCR on 26,640 archived screens

We ran the universal Mac build on **26,576 synthetic screens with 1,092,766 labeled lines** and 64 text-free controls. All images had appeared in earlier evaluations. An earlier run on the main set exposed integer-sign and Hindi recognition regressions. We revised the reader before this replay. These figures measure behavior on known inputs.

In these tables, **Universal** is the 0.1.0 release with the V4 models. **V4** is the earlier build that used the same language packs.

## Universal build

| Set | Screens | Exact lines | Recall | Precision | Box recall | CER ↓ | Box + ID | Extras ↓ | Perfect screens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | 24,000 | 962,943 / 983,118 | 97.948% | 97.590% | 99.474% | 1.202% | 99.086% | 8,780 | 13,058 |
| Main · mixed | 2,400 | 110,597 / 113,631 | 97.330% | 96.938% | 99.420% | 1.368% | 98.650% | 1,119 | 818 |
| Crowded | 2,000 | 75,098 / 82,000 | 91.583% | 92.771% | 96.874% | 3.589% | 91.767% | 1,513 | 234 |
| Crowded · 15 | 1,000 | 29,435 / 32,000 | 91.984% | 92.963% | 97.219% | 3.519% | 92.461% | 553 | 169 |
| Crowded · 24 | 1,000 | 45,663 / 50,000 | 91.326% | 92.647% | 96.654% | 3.635% | 91.328% | 960 | 65 |
| V4 confirmation | 576 | 24,583 / 27,648 | 88.914% | 73.159% | 96.698% | 13.785% | 90.473% | 6,867 | 2 |

- **Main** has 1,000 screens per source locale across 24 locales. Each group has 500 regular, 200 dense, 200 hard and 100 mixed screens. Main · mixed is a subset.
- **Crowded** combines two equal-sized sets with 15 or 24 languages visible together. The 24-language set has more lines per screen.
- **V4 confirmation** is the original V4 panel. Every screen has two labels in each of 24 languages. The panel crosses eight layouts with six display conditions.

**Text-free controls**

Each reader produced 324 spurious lines on 25 of 64 screens. All came from the illustrated controls. The 16 flat backgrounds and 16 screens of textless interface elements stayed blank. Controls are separate from recall and CER. Both readers completed all 26,640 reads without a failure.

## Paired change from V4

A win is a newly exact line. A loss is a previously exact line the universal build missed or misread. Differences are universal minus V4. Recall changes and intervals are in percentage points.

| Set | V4 recall | Wins | Losses | Net lines | Δ recall | 95% interval | Δ extras |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | 97.937% | 114 | 4 | +110 | +0.0112 | +0.0090 to +0.0135 | +49 |
| Main · mixed | 97.326% | 4 | 0 | +4 | +0.0035 | +0.0009 to +0.0071 | +14 |
| Crowded | 91.535% | 39 | 0 | +39 | +0.0476 | +0.0341 to +0.0622 | +1 |
| Crowded · 15 | 91.922% | 20 | 0 | +20 | +0.0625 | +0.0375 to +0.0875 | +1 |
| Crowded · 24 | 91.288% | 19 | 0 | +19 | +0.0380 | +0.0220 to +0.0560 | +0 |
| V4 confirmation | 88.889% | 7 | 0 | +7 | +0.0253 | +0.0109 to +0.0434 | -2 |

The main set gained 110 exact lines but added 49 extras, lowering precision from 97.596% to 97.590%. The four losses were two missing media timestamps and two map labels. One Bengali label lost a combining mark. A backslash replaced a space in an Indonesian label. In the crowded set, 38 of the 39 gains came from one poster layout. All seven V4 confirmation gains came from the inbox layout.

## How the scores work

The universal build ran on Apple silicon using native-resolution PNGs with `./sokol --stream --device coreml --angles --world-packs ./SokolPacks`. Each image received one independent request with a numeric filename and a reset. No language hints, reference crops or retries were supplied. Both readers used the same language packs. We rescored the original V4 first responses with the frozen scorer, matched each image and reference record by SHA-256, and checked that V4 aggregates reproduced the archived figures.

- Boxes match one to one at intersection over union ≥ 0.50. Assignment maximizes the number of matches, then total overlap, using geometry alone. Box recall divides matches by reference lines.
- Exact lines also require identical Unicode NFC text, including case, spacing and punctuation. Recall divides exact lines by all references. Precision divides them by predictions. Unmatched predictions count as extras. A perfect screen has every reference exact and no extras.
- Spatial character error rate (CER) counts Levenshtein edits on matches, missed reference characters and extra predicted characters, divided by reference characters. This metric trims and collapses whitespace after NFC and counts Unicode code points.
- Box + ID requires a matched box and the correct explicit language tag on a known monolingual line containing letters. Misses and abstentions count against it. Text can still be wrong. The CSV column `joint_exact_identified` also requires exact text. `all_exact_identified` counts screens with at least one such line in each required language.
- Intervals use 10,000 paired whole-screen bootstrap draws with replacement, NumPy PCG64 seed 20261229 and percentiles 2.5 and 97.5. Strata preserve source locale and tier for main, language count and layout for crowded, and layout and condition for V4 confirmation. Reused templates and phrases limit interpretation beyond these sets.

Exact reproduction requires the original private images and label manifests. No new training-overlap audit or native-speaker review was performed for this replay.

## Aggregate data

[Both readers](overview.csv) · [Paired changes](comparisons.csv) · [Source locales](locales.csv) · [Screen layouts and tiers](screen-slices.csv) · [Confirmation typography](confirmation-slices.csv) · [Build and scorer hashes](identities.csv)

[Line languages](languages.csv) assign each reference to its own language, which can differ from the screen locale. `und` is undetermined and `mul` is multilingual. Reference-only CER excludes extras, which have no reference language. See [extras by predicted tag](extra-tags.csv) and [paired language changes](language-changes.csv). Per-language intervals are available only for V4 confirmation. Empty cells indicate an undefined rate or an unavailable interval.
