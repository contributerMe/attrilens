# Second-Hand Fashion: proposed mapping

## Status and source

This mapping is a review draft for the clothing portion of the single combined AttriLens dataset. It is based on the original dataset documentation, the processed dataset's schema and the first 100 processed training records previously inspected. It is not the result of a full-dataset audit, and the mapping has not been run on the complete dataset.

- Original version 3: [Clothing Dataset for Second-Hand Fashion](https://zenodo.org/records/13788681), CC BY 4.0; approximately 31,638 garments plus the separately described `test100` set. The source describes item IDs, front and back photos, and brand-label images where available.
- Candidate processed release: [wargoninnovation/clothingdatasetsecondhand](https://huggingface.co/datasets/wargoninnovation/clothingdatasetsecondhand), marked CC BY 4.0 and derived from the original. Its card reports 30,192 training and 12,940 test image records, resized to 224 × 224 with background removal. Image records are not independent garment counts.
- Record the exact release revision, retrieval date, license and required credit in the source registry before ingestion. Verify that the copied cloud-storage workflow is permitted. The two versions have different formats, image sizes and processing; do not mix their records without an explicit cross-version deduplication and provenance plan.

## Proposed field mapping

| Source | AttriLens field | Proposed handling |
| --- | --- | --- |
| Dataset identity | `source_id` | Assign a stable identifier for the exact processed or original release; preserve its version separately in the source registry. |
| Original garment ID / processed filename | `source_item_id`, `item_id` | Prefer the documented original garment ID. Processed filenames such as `front_2023_11_06_07_07_20.png` suggest a shared timestamp after the view prefix; treat that as a candidate grouping key only after checking uniqueness, other filename formats, collisions, view matches and conflicts. Prefix item IDs with the source ID. |
| `filename`, `image_type` | `images[].image_id`, `images[].view` | Preserve the source filename, map verified front/back views and leave unknown views unknown. Record a cloud-relative image path, dimensions and checksum after ingestion. |
| Source context | `category` | Set to `clothing` for records in the verified garment subset. Do not map the source field named `category` here: it represents a listing department. |
| `type` | `item_type` | Normalize case and whitespace; map verified synonyms such as `T-shirt` → `t-shirt`, `Jeans` → `jeans`, `Trousers` → `trousers`, and `Dress` → `dress`. Retain original type in provenance. Keep other garment types for broad coverage; the initial six are evaluation targets, not an inclusion filter. |
| `type` | `subcategory`, optional subtype | Apply a reviewed type-to-subcategory lookup only when unambiguous. Preserve meaningful distinctions such as denim jacket or winter jacket as subtypes if their mapping is agreed; don't infer that every jacket is denim. Unmapped types remain unknown and are reported. |
| `category` | `attributes.department` | Map `Ladies` / `ladys` → `women`, `Men` / `men` → `men`, `Children` / `children` → `children`, and `Unisex` / `unisex` → `unisex`. The raw label is a product-listing category, not a claim about the wearer. |
| `colors` | `attributes.colors` | Parse the source's list-like string safely; trim, normalize case and map verified color names to the agreed vocabulary. Preserve multiple colors. Missing or unparseable values become unknown, with the raw value recorded for review. |
| `pattern` | `attributes.pattern` | Map verified terms such as `Plain` → `plain`, `Striped` → `striped`, `Floral print` → `floral`, and `Checkered print` → `checkered`. Blank and ambiguous `none` require source-definition review and should initially be unknown, not assumed plain. Preserve `Other` as its own source value until we agree how to use it. Some source values describe material, decoration or transparency rather than pattern; review instead of blindly mapping. |
| `trend` | `attributes.visible_style` | The source describes this as garment style. Normalize `Denim` / `denim` → `denim` and `Sports` / `sports` → `sports` as candidate labels. Blank, `none` and `No trend` are not negative evidence for denim; leave unknown unless source semantics establish otherwise. Do not equate visual style with verified fiber composition. |
| `cut` | `attributes.fit`, `attributes.neckline`, possibly other details | Decode the processed ClassLabel to its string before parsing the list-like value safely. Separate reviewed terms such as `Regular`, `Loose` and `Tight` from `V-collar` and `Turtle neck`. `C-collar`, `Collar`, `Long` and `Cropped` need source-definition review before a precise normalized mapping. Contradictory or multiple fit/neckline values remain unknown or flagged for review rather than arbitrarily resolved. |
| `description` | Source text only initially; `description_en` unknown unless verified | Samples include English, Swedish and blanks. Preserve original text and language/provenance where available. Do not copy Swedish text into an English-only field or assume an unverified translation is ground truth. The app's editable description can be assembled later from supported predictions and seller input. |
| `brand`, `brandtext`, `size`, `sizetext`, `material` | Optional source metadata, not automatic visual targets | Preserve if useful and allowed, with missing values explicit. Size, brand and composition may come from a tag or inspection rather than the selected photo. Seller input or reliable label reading is required for the listing. |
| `condition`, `stains`, `holes`, `pilling`, `smell`, damage fields | No prediction target in initial version | Condition and wear remain seller-provided. Do not derive or train the model on these fields as targets; retain only if a justified, permitted metadata need is approved. |
| `usage` | No listing usage target | The source uses this for sorting destination such as reuse or recycle; it does not mean clothing occasion or intended use. Do not map it to casual, formal or sportswear. |

## Example mapping

The first-100-record preview contains `front_2023_11_06_07_07_20.png` with source labels `type=Shorts`, `category=Men`, `colors=['Blue']`, `trend=Denim`, and a blank `pattern`. A proposed normalized item would have `category=clothing`, `item_type=shorts`, `department=men`, `colors=[blue]`, and `visible_style=[denim]`; the pattern remains unknown rather than being invented as `plain`. The timestamp is only a candidate item ID until grouping checks pass. This is a source-label mapping example, not a model prediction.

## Data checks before bulk preparation

1. Inspect a small sample of original and processed images, including front/back/tag views, to confirm filename grouping, visual evidence and whether resizing or background removal hides useful details.
2. Decode source ClassLabel IDs through their release-specific vocabulary. Validate list-like fields, map spelling/case variants, and report unmapped, contradictory, empty and unknown values.
3. Count distinct garments as well as image records for each agreed item type, department and attribute. Full class counts are not yet available; the dataset viewer previously rate-limited a complete metadata scan.
4. Check front/back or duplicate image records across the source's train/test splits. Group all views and duplicates by verified item before creating AttriLens splits; isolate any grouping ambiguity for review.
5. Check whether each item-level label is visible in the view used for training. Avoid learning size, composition or brand from an image that cannot establish it.
6. Document mapping rules, source version, license, transformations, quality reports and split assignments. Keep the separate real-resale evaluation and unfamiliar-item test examples untouched during model and threshold selection.

## Open choices

- Start with the processed 224 × 224 version for easier inspection, or the larger original photos for finer details? Compare representative images before deciding.
- Agree on the exact allowed item-type, color, pattern, style, fit and neckline vocabularies after inspecting source definitions and full distributions.
- Decide how to represent label provenance and uncertain or multi-valued fit/neckline in the final schema.
