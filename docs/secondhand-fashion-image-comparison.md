# Second-Hand Fashion: image comparison

Reviewed three matched front-view photos on 12 December 2026. The samples are the first three processed training records and are not random or representative of the dataset. The original photos were read by partial requests from the original archive; the processed images are JPEG previews provided by the dataset viewer, which may differ in format from the stored Parquet image bytes. Filenames were matched after accounting for the `.jpg` / `.png` extension difference and visually checked. No full image dataset was downloaded.

The six small files are kept locally under `data/review-samples/clothing/` for review and excluded from Git. They are source images, not images owned by AttriLens. They are not intended as a training set.

| Sample | Original | Processed viewer preview | Source record |
| --- | --- | --- | --- |
| Patterned trousers | [Original](../data/review-samples/clothing/1-original.jpg) | [Processed](../data/review-samples/clothing/1-processed.jpg) | `front_2023_09_13_05_18_15` |
| Denim shorts | [Original](../data/review-samples/clothing/2-original.jpg) | [Processed](../data/review-samples/clothing/2-processed.jpg) | `front_2023_11_06_07_07_20` |
| Dark trousers | [Original](../data/review-samples/clothing/3-original.jpg) | [Processed](../data/review-samples/clothing/3-processed.jpg) | `front_2023_06_29_13_15_53` |

## Observations

- Each sampled original is 1280 × 720; each processed viewer preview is 224 × 224. The processed previews show the same garments rotated upright and with their background removed. Their proportions and appearance may have been changed by preprocessing; inspect the stored processed files and transformation pipeline before drawing a general conclusion.
- In the original patterned trousers image, the individual motifs and fabric detail are easier to inspect. The smaller preview still shows the main pattern but loses fine detail.
- The original denim shorts retain more detail in seams and texture; the small preview retains the main shape and blue color.
- The dark trousers show how small, low-contrast details and a small logo are harder to see in the preview. Brand recognition should not be assumed from either version.
- The original images have a repeated sorting-table grid. That controlled background differs from seller photos and could become a shortcut for a model. The processed viewer previews remove it, but those images also differ from ordinary uploads.

## Recommendation for review

Retain the **original images in the cloud** as the source of truth if their license and storage workflow permit it. Generate resized training inputs as needed, while preserving the ability to test different resolutions and preprocessing. Treat the processed version as a useful compact comparison, not automatically as the only training input. The full original archive is 26.8 GB; the processed release is approximately 2.56 GB. These three examples are not sufficient to establish which version gives better model performance.

## Sources

- Original: Farrukh Nauman, Wargön Innovation AB and Myrorna AB, [Clothing Dataset for Second-Hand Fashion, version 3](https://zenodo.org/records/13788681), CC BY 4.0. Follow the source's complete attribution requirements.
- Processed: [wargoninnovation/clothingdatasetsecondhand](https://huggingface.co/datasets/wargoninnovation/clothingdatasetsecondhand), derived from the original; the dataset card requests citation of both versions.
