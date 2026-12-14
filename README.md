# AttriLens

AttriLens is an experimental image-based resale listing assistant. It aims to suggest editable item types and visible attributes from a single product photo, helping sellers create listings faster. This repository contains a first Kaggle-trained multi-task model and the dataset and evaluation workflows behind it; it is not yet a production application.

## Current model

The model combines a frozen [`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32) image encoder with a trained shared neural network and separate classification heads. It predicts:

- **Item type:** 12 supported clothing, housewares and appliance types.
- **Color:** 12 single-color labels, trained and evaluated on labeled clothing only.
- **Pattern:** 7 labels, trained and evaluated on labeled clothing only.

The model returns closed-set classifications; it does not reliably reject unfamiliar items. Material, brand, size, functionality and condition are not model outputs. The seller supplies condition. The pretrained encoder was **frozen** during this experiment; only the multi-task network and heads were trained. The saved head alone is not a complete standalone model: inference also requires the exact encoder revision and image processor recorded in [model-config.json](models/multitask-v0/model-config.json).

## Validation results

The same selected validation images were used for item-type comparison. Macro-F1 averages class F1 scores, while top-3 accuracy measures whether the true label appeared in the first three suggestions.

| Task | Model | Examples | Top-1 accuracy | Top-3 accuracy | Macro-F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Item type | Zero-shot CLIP baseline | 773 | 74.0% | 95.7% | 81.7% |
| Item type | Trained multi-task head | 773 | 87.3% | 99.7% | 88.6% |
| Clothing color | Trained multi-task head | 375 | 84.3% | 97.3% | 73.7% |
| Clothing pattern | Trained multi-task head | 186 | 80.6% | 95.2% | 76.0% |

See the full [baseline](results/zero-shot-validation.json) and [multi-task](results/multitask-validation.json) reports for per-class metrics. Color and pattern results cover only a subset of labeled clothing; they cannot be generalized to other categories. Some classes have few validation examples. The model checkpoint was selected using validation metrics, so these results are for development; the held-out test set has not been evaluated.

The combined dataset has strong correlations between source and category, and candidate garment grouping, near duplicates and image selection need further review. No independent shopkeeper-photo or unfamiliar-item evaluation has been completed. These metrics are not production guarantees or calibrated confidence scores.

## Dataset and workflow

The experimental combined dataset uses selected records from [Second-Hand Fashion](https://huggingface.co/datasets/wargoninnovation/clothingdatasetsecondhand), [Amazon Berkeley Objects](https://amazon-berkeley-objects.s3.amazonaws.com/index.html), and the [TudoBonus review sample](https://huggingface.co/datasets/TudoBonus/tudobonus). It has 7,722 item records and 16,399 image records in the saved run. Source items were capped for the first build; this is not the entirety of the upstream datasets. Images and bulk manifests are not included in this repository. See [source selection and attribution notes](docs/combined-source-selection.md), [clothing mapping](docs/secondhand-fashion-mapping.md) and the [preprocessing findings](docs/combined-preprocessing-findings.md). Check the exact source licenses, notices, model terms and permissions for the intended use and distribution, including the documented ABO licensing discrepancy.

Kaggle notebooks run data processing and GPU training in the cloud:

1. [Build the combined dataset](notebooks/kaggle_combined_dataset.ipynb), using internet and sufficient runtime storage; save the output.
2. Attach the saved dataset output and run [preprocessing and zero-shot evaluation](notebooks/kaggle_preprocessing_baseline.ipynb). Save its output.
3. Attach both saved outputs and run [multi-task training](notebooks/kaggle_multitask_training.ipynb) with a GPU and internet. The [training script](scripts/train_multitask_kaggle.py) is embedded in that notebook.

The training run rejoins the pinned clothing release to obtain color and pattern labels. It uses masked losses for missing attribute targets, one heuristic-selected view per item, a frozen encoder and validation-based checkpoint selection. The notebooks' package installs, runtime and Kaggle availability may change; verify the steps for your environment. A saved notebook output is not automatically a persistent Kaggle Dataset.

## Run the Gradio demo

The demo runs inference locally on CPU; it does not train a model or download the dataset. Install Python 3.12 or 3.13 and run:

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e .
python app/gradio_app.py
```

Open http://127.0.0.1:7860, upload a photo and click **Suggest attributes**. The first prediction downloads the pinned pretrained CLIP checkpoint into the Hugging Face cache; this requires internet and additional local disk space. Later predictions reuse the cached weights. The first load can take time and CPU inference may be slow. Use photos you have permission to test; the interface does not upload them to a public share link.

Choose or enter the item type. Clothing types display color and pattern suggestions; the user can select another option or enter their own. The seller supplies condition and can edit the resulting draft. The model always suggests one of its known item types and cannot reliably identify unfamiliar products. Its clothing color and pattern models are not supported for household items or appliances. Scores are not calibrated and are not displayed as confidence.

## Project structure

- `scripts/`: Kaggle dataset build, preprocessing, baseline and training code.
- `notebooks/`: runnable cloud workflows and earlier exploratory notebooks.
- `models/multitask-v0/`: trained head and model configuration; pretrained encoder weights are not bundled.
- `results/`: validation and preprocessing reports.
- `src/attrilens/`: local manifest checking and grouped split utilities.
- `docs/`: product requirements, source research and dataset decisions; some documents are historical drafts.

Run the lightweight local checks with Python 3.12+:

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
```

There is currently no inference API. Next steps are broader attribute labels, improved item and duplicate grouping, a separate real-world evaluation set, and an inference pipeline that uses the same encoder revision and image preprocessing as training.
