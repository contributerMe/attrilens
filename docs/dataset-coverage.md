# Dataset coverage and unfamiliar items

Working notes based on the dataset documentation and samples inspected. Counts below are not model results. Confirm the exact data release, usage terms, label meanings, image availability and coverage before training.

## Product behavior

The initial item types in the PRD are a starting point for dataset inspection and evaluation, not an exhaustive restriction on what a seller may upload. The system should not force an unfamiliar item into a known class. It should suggest a broader category when supported, indicate uncertainty when it cannot identify a specific item or attribute, and allow the seller to supply or correct details. A seller-provided item type can then be used in an editable description.

For example, if a spoon set is uploaded and a reliable specific prediction is unavailable, the app might suggest `Housewares` and ask the seller for the item type, rather than assert that it is a pan. This is intended behavior, not a guarantee of model performance. Measure recognition, incorrect confident predictions and rejection of unfamiliar examples on held-out data. Confidence thresholds require validation, and a model can be confidently wrong.

Consider a pretrained zero-shot vision-language baseline to explore a broader item vocabulary, alongside supervised models for categories and attributes with sufficient labels. Evaluate it before deciding whether to use it. An open vocabulary is not a guarantee that any arbitrary item will be recognized, and the chosen model and its use terms must also be checked.

## Clothing: Second-Hand Fashion

The processed release includes type, listing department, colors, pattern, style and a combined cut field that includes fit and neckline. All six initial item types appear in the first 100 training records inspected; these are not full-dataset counts. Sleeve length has no dedicated field in the inspected schema. Brand, size and material can be present in labels without being visible in the image.

The original and processed releases state CC BY 4.0 with attribution. Confirm class balance, per-field coverage, item grouping, image suitability and exact release terms before use. Training-set full counts could not be obtained from the viewer due to rate limits; do not infer them from the sample. Source: https://zenodo.org/records/13788681 and https://huggingface.co/datasets/wargoninnovation/clothingdatasetsecondhand.

## Housewares: PACO and ABO

PACO-LVIS training annotations inspected contain the following object and image counts. A photo may contain several objects; attribute counts represent object annotations with at least one label of that group, not independent products.

| Item | Objects | Images | Color | Pattern/marking | Material | Transparency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mug | 1,695 | 770 | 569 | 595 | 591 | 594 |
| Bowl | 4,993 | 1,822 | 1,453 | 1,550 | 1,517 | 1,548 |
| Plate | 4,992 | 1,842 | 1,732 | 1,680 | 1,630 | 1,677 |
| Cooking pan | 604 | 216 | 200 | 183 | 181 | 181 |

PACO defines additional object classes, including spoons, and part labels including mug and pan handles. The counts and usability of those other classes and parts have not yet been inspected. Missing annotations do not prove an attribute or part is absent. PACO's repository code is MIT licensed, but separate annotation terms and source-image rights remain to be verified. Source: https://github.com/facebookresearch/paco.

The inspected ABO metadata shard contains 9,232 listings, including 22 drinking cups, 4 frying pans, 3 plates and 1 bowl. These are one-shard counts, not dataset-wide totals, and labels are not necessarily visually verifiable. ABO states CC BY 4.0 with attribution. Source: https://amazon-berkeley-objects.s3.amazonaws.com/index.html.

## Appliances: TudoBonus and ABO

Matching the first page of TudoBonus image-folder IDs to metadata produced a convenience sample, not a representative dataset-wide count:

| Item | Matched interactions | Metadata image records | Distinct SKUs |
| --- | ---: | ---: | ---: |
| Microwave | 166 | 829 | 15 |
| Washing machine | 214 | 913 | 23 |
| Refrigerator | 175 | 699 | 52 |
| Blender | 0 | 0 | 0 |

Product type, color and brand are available for these three covered types in this sample, but brand is not necessarily readable in every image and color labels may include finishes. Configuration and component labels were not found as dedicated CSV fields. Some file paths were verified, not every image. The dataset card describes the current release as a review sample and says the full image set is pending; verify permitted use and actual access before relying on it. Source: https://huggingface.co/datasets/TudoBonus/tudobonus.

The ABO sample had 3 `FOOD_BLENDER` listings; its full blender count is unknown. More suitable labeled data may be needed for blenders, appliance configuration and components.

## Data preparation

Map compatible labels from approved sources to an English schema, preserve source and item identifiers, represent missing labels as unknown, and keep related views and duplicates in the same split. Inspect class distributions and evaluate on a separately held-out set of real resale photos. Seller-entered condition is not a prediction target.
