# Training records

This release supports inference and evaluation. The records below identify where the weights
came from, which checkpoints were selected and how text became model input. The original
training shards, orchestration scripts and optimizer state are outside the release.

- **Screen reader.** The [initial run](../models/training/provenance-v1.json) used synthetic
  text. The [checkpoint history](../models/training/provenance.json) records later stages
  and the selection of step 311500. The [alphabet](alphabet.json) fixes the output indices.
- **Other scripts.** The [CJK](cjk/), [Indic and Thai](indic/) and [right-to-left](rtl/)
  folders contain character inventories and generation records. The
  [expanded CJK alphabet](han16/NOTICE) preserves the first 8,192 indices.
  See [V4 pack sources](../models/v4/SokolPacks/sources.json) for the deployed configuration.
- **Additional text.** The [supplement](supplement/NOTICE) and [web](web/NOTICE)
  records cover sources, filters and licenses. Their terms apply to the underlying data.
- **Crop extraction.** [screen_crops.rs](screen_crops.rs) runs detection on rendered
  training pages, then uses their annotations to select and label line strips. It expects
  a training split with its own `train.jsonl`. Keep evaluation images separate.

[Model card](../MODEL_CARD.md) · [Weights](../models/) · [Third-party notices](../THIRD_PARTY.md)
