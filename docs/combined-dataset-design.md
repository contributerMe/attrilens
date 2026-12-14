# AttriLens combined dataset: working design

## Goal

Build one versioned dataset for product recognition and category-specific listing attributes across clothing, housewares and household appliances. The initial item types in the PRD guide data collection and evaluation; the app should allow other items and request seller input when predictions are uncertain.

Store the bulk images in cloud storage rather than on the Mac. Use English for the normalized labels and listing output. Condition is supplied by the seller and is not a model target.

## Storage and data flow

The working target is private Kaggle storage, subject to account capacity, source access and each source's permitted uses. Kaggle notebooks perform ingestion and transformation remotely where practical. No cloud resources or datasets have been created yet.

```text
Approved source datasets
        ↓
Cloud raw copies, preserved by source and version
        ↓
Validation, normalization and item-level grouping
        ↓
One versioned AttriLens dataset:
  images/ + items.jsonl + images.jsonl + source registry + reports
        ↓
Training and evaluation in Kaggle
```

Import from a remote source directly where possible; otherwise use an authorized method supported by the source and Kaggle. Respect the source's access conditions, copying and redistribution permissions, and rate limits. Download and process in bounded batches; retry failures and record them. Kaggle inputs, notebook output and scratch storage have different persistence and size limits, so verify actual capacity before selecting how to store each source. A private Kaggle dataset or persistent notebook output is a candidate for the curated version; select the mechanism after checking source terms and account access. Keep local files to code, reports and small approved samples unless agreed otherwise.

## Logical layout

```text
attrilens-v1/
├── images/
│   ├── shard-00000/             # image files, grouped into manageable shards
│   └── ...
├── items.jsonl                 # one record per source item
├── images.jsonl                # one record per image or view
├── sources.json                # source versions, terms and attribution details
├── schema.json                 # schema version and allowed label vocabulary
└── reports/                    # counts, missing values, validation and split audit
```

This is one logical dataset. Separate manifests represent items and their images so a garment with front and back photos does not become two independent products. Paths in the manifests are relative to the dataset root, not original-provider URLs. Preserve original source identifiers and source-image references for provenance where appropriate, but training reads the copied cloud images.

## Item schema

One JSON object per item; category-specific keys may be absent when inapplicable. `null` or an explicit `unknown` status means a value is not established. An empty list is used only where it is known that there are no applicable values, not as a substitute for missing labels. Preserve the distinction between unlabeled and negative.

```json
{
  "item_id": "secondhand-fashion:example-123",
  "source_id": "secondhand-fashion",
  "source_item_id": "example-123",
  "category": "clothing",
  "subcategory": "outerwear",
  "item_type": "jacket",
  "attributes": {
    "department": "men",
    "colors": ["blue"],
    "pattern": "plain",
    "visible_style": ["denim"],
    "neckline": null,
    "fit": null
  },
  "description_en": null,
  "split": "train"
}
```

The record is illustrative, not a real example or measured result. Household items and appliances use their own applicable attribute keys as described in `attribute-schema-draft.md`. Attributes are targets only when the source supports them and their visual relevance and quality have been checked. Nonvisual fields such as size, voltage and exact fiber composition must not be treated as image-predictable just because a source has a label. Record annotation origin and any transformation in a data dictionary or per-field provenance where needed; distinguish source labels, human labels and generated labels.

## Image schema

One record per photograph or view:

```json
{
  "image_id": "secondhand-fashion:example-123:front",
  "item_id": "secondhand-fashion:example-123",
  "path": "images/shard-00000/example-image.jpg",
  "view": "front",
  "sha256": "<sha256-of-stored-file>",
  "width": 1280,
  "height": 720
}
```

Store original and processed file hashes separately if images are transformed. Track how resizing, cropping or format conversion was performed. Item-level labels may describe something not visible in every view; record visibility or limit the applicable training images where the evidence permits.

## Source registry

For each source record its name, owner, official URL, exact version, retrieval date, license and access terms, any permitted transformations, and required attribution. Include only sources whose terms permit the actual use, copying and storage workflow. Do not describe third-party images as owned by AttriLens. Preserve notices and terms on redistribution; code, original contributions, labels and images may have different rights.

Candidate sources for investigation, not a final approved list:

| Source | Potential use | Open check |
| --- | --- | --- |
| Second-Hand Fashion | Real used garments, item types, colors, patterns and some style/cut labels | Check class counts, label quality and item grouping; retain CC BY attribution |
| PACO-LVIS | Household objects and visual attributes | Verify annotation and individual source-image terms and check relevant class counts |
| Amazon Berkeley Objects | Product catalog metadata and images | Confirm class and label coverage, and retain CC BY attribution |
| TudoBonus | Remanufactured appliance photos and metadata | Confirm review-sample terms, available image paths, coverage and attribution |

## Splits and quality checks

1. Validate that image files exist, are readable and match the expected item and source. Record failures; do not silently drop them.
2. Normalize labels with versioned source-specific mappings. Check for missing, conflicting and invalid values and image/label mismatches.
3. Identify exact duplicates with hashes, then investigate near duplicates and product variants where feasible, including across sources. Preserve provenance when a duplicate is found.
4. Assign train, validation and test at item or duplicate-group level, not individual image level. Keep all views together. Aim for 80/10/10 where feasible; record and justify deviations, stratifying where possible without breaking groups.
5. Keep a separate real-resale test set and unfamiliar-item examples, neither used to tune thresholds or choose models. Use validation data to compare models and set thresholds.
6. Report counts by source, item type and attribute; include missingness, class balance, duplicate handling, license/access status and split overlaps. Counts are not performance results.

## Versioning and outputs

Assign each release a version and preserve its schema, source versions, transformation code version, split seed and reports. Do not overwrite a published version in place. Keep trained weights, model configuration and evaluation results associated with the dataset version used. Review any redistribution or sharing requirements before publishing a dataset or derived materials.

## Decisions still needed

- Confirm the first source and inspect a small representative sample before ingesting the full source.
- Specify initial label vocabularies and category mappings from actual source data.
- Confirm how source image data can be imported and retained in the user's Kaggle account, and whether terms permit that workflow.
- Decide how to collect and label real resale photos and unfamiliar-item examples for evaluation.
