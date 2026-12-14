# Clothing sample audit — 12 December 2026

The user ran `kaggle_clothing_audit.ipynb` on Kaggle against `wargoninnovation/clothingdatasetsecondhand`, revision `2056e79dc1771bf32a67ad0f437b0250041ec117`. The report covers the first 1,000 image records from each of the source's train and test splits. It is a convenience sample, not a representative or complete count and not a model evaluation.

- 2,000 image records: 982 front and 1,018 back. All matched the candidate timestamp filename pattern; no image-byte failures were reported.
- The candidate grouping yielded 1,955 distinct timestamps and no conflicting type labels within a candidate group. This is encouraging but does not verify that each timestamp uniquely identifies a garment.
- 18 candidate timestamps occur in both source splits. This suggests related views could cross those splits, but the candidate grouping needs verification. No exact image hashes crossed the sampled source splits; different views would not have identical hashes.
- Type counts are image counts, not independent garments. Raw labels include whitespace variants (`Tank top` and `Tank top `) and possible typos (`Jacker`); mappings need review, not automatic assumptions. The report does not establish full class balance.

## Next step

Run the same notebook at the pinned revision with `MAX_ROWS_PER_SPLIT = None` on Kaggle to audit both full source splits. This streams the source data in the Kaggle environment and can take considerable network/time and runtime resources. Save its version and report; do not infer complete results from this sample. Inspect examples of matching timestamps and mismatches before adopting the grouping as garment identity. Then create new group-aware splits, check exact and near duplicates across the complete data, and inspect class coverage and label visibility before training. Source and model terms and intended storage use still need confirmation. The sample report was supplied in chat; detailed source rows and image examples were not supplied.

## Full audit received

The full report is [stored here](../data/reports/clothing/full-audit-2026-12-12.json). It contains 30,192 train and 12,940 test image records, 21,541 candidate groups, 24 groups with conflicting type labels, 9,096 candidate groups across the source splits, 95 exact image hashes across those splits, and no image-byte failures. These are audit counts, not model performance. Candidate groups remain unverified and may contain collisions. The next experimental notebook combines source splits and groups by candidate timestamp and exact hash before assigning new splits; it excludes conflicting groups and does not detect near duplicates.
