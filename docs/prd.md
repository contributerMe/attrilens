# PRD: AttriLens, Product Attribute Prediction from Images

Draft for the Hammoq interview assignment · updated 12 December 2026

## Context and goal

Hammoq supports resale across a range of products, including apparel and accessories, housewares, electronics, and outdoor and specialty gear. Sellers need to identify items and describe them accurately when creating listings.

**Goal:** given a photo of a resale item, identify the item and suggest relevant, structured listing attributes with confidence scores. Flag uncertain predictions for human review and leave condition and other attributes that cannot be established from the image for the seller to complete.

The product should reduce listing effort while helping sellers stay in control of listing accuracy. A photo does not necessarily reveal an item's size, brand, functionality or full condition.

## Assumptions and open questions

| Question | Working assumption |
| --- | --- |
| Which products? | Start with the clothing, housewares and appliance item types below; design to extend to electronics and outdoor gear. Dataset coverage and evaluation may require adjustments. |
| Which attributes? | Use a shared set where relevant, plus attributes specific to each product category. Availability depends on visible evidence and training labels. |
| Will Hammoq provide data? | Assume no; investigate public datasets and their licenses. |
| Must we train a model, or can we call a vision API? | Assume we must train or fine-tune a model. |
| One photo or several per item? | Require one clear main photo and allow additional photos. Establish a single-image baseline, then evaluate whether multiple views improve prediction. |
| Image only or image plus seller-provided item name? | Start with an image-only baseline; ask whether an optional seller-provided name should be part of the intended input. Compare both approaches if appropriate. |
| What is evaluated? | Assume reasoning, evaluation quality and a working demo. |
| Deadline and deliverable? | About 2 days; code repository, demo and short report, subject to confirmation. |
| Latency or cost limits? | Under 1 second per image on a GPU is a proposed target, subject to measurement. |

## Product scope and attributes

The system first identifies an item or product category, then returns attributes applicable to that category. The item types below are an initial focus for data and evaluation, not an exhaustive restriction on uploads. When an item is unfamiliar or a specific prediction is uncertain, suggest a broader category when justified and let the seller enter or correct its type and attributes. The exact labels and reliable predictions depend on the available datasets and their suitability for resale photos.

### Input options for feedback

1. **Photo only:** the seller uploads a photo and the model suggests the category, item type and relevant attributes. This minimizes seller effort and provides an image-only baseline, but similar-looking items or hidden details may be difficult to identify.
2. **Photo plus an optional seller-provided item name:** the seller also enters a short name such as “spoon set,” which can help categorize the item alongside the photo. This requires extra input and a name may be vague, incorrect or conflict with the image; the system should surface uncertainty and allow correction rather than blindly trust it.

The expected input is an open question for the interviewer. If both inputs are evaluated, report image-only and image-plus-name results separately and assess disagreements. A seller-provided name is not ground truth at inference time.

| Product group | Example item types | Candidate attributes |
| --- | --- | --- |
| Clothing | T-shirts, shirts, jackets, jeans, trousers, dresses | Listing department, item type, color, pattern, visible style such as denim, neckline and fit where supported |
| Housewares and cookware | Mugs, bowls, plates, pans | Item type, color, pattern, visible material, transparency and visible components where supported |
| Household appliances | Microwaves, washing machines, refrigerators, blenders | Item type, color, visible configuration and components where supported; brand if a label can be read reliably |
| Electronics and tech, later | Used devices and electronics beyond the initial appliances | Item type, color; other visible fields subject to evidence |
| Outdoor and specialty gear, later | Secondhand outdoor equipment | Item type, color; other visible fields subject to evidence |

These are candidate fields, not a promise that every field can be inferred from a photo or learned from available data. Size, exact material, brand and model require seller input unless an appropriate visible label can be read reliably. Condition is always provided by the seller in this version; the model does not predict condition or visible wear. Photos can conceal wear, and appearance cannot establish whether an item functions. Return unknown or request seller input when evidence is insufficient.

**Initial scope:** data exploration, an item classification and attribute prediction baseline, a fine-tuned model, evaluation, an inference API and a simple upload demo for the item types above. Accept one clear photo of a single reasonably visible item, including photos with real-world backgrounds; allow optional extra views. The seller supplies condition and can edit a draft English listing description assembled from supported predictions and seller-provided details. The final supported training targets depend on dataset coverage and evaluation.

**Out of scope initially:** automated condition or wear assessment, pricing, title generation, marketplace publishing, measurements, functional testing, and detecting several items in one photo. OCR for visible tags and multi-view prediction are possible extensions if time and data permit.

## Modeling approach

Start with a pretrained vision encoder rather than training an image model from scratch. Fine-tuning uses existing visual representations and requires less data and compute.

1. Build a zero-shot classification baseline with a pretrained CLIP or SigLIP model, using item and attribute label names as text prompts where appropriate.
2. Train classification heads on labeled data with the encoder frozen. Predict attributes only when they apply and labels are available.
3. If justified by validation results and available compute, unfreeze the last few encoder layers with a lower learning rate.
4. Compare a shared model with a staged approach if feasible: an item/category classifier routes to category-specific attribute models. Measure routing errors as well as attribute performance, since incorrect routing can affect every downstream prediction.

Use validation data to compare approaches and choose review thresholds. Consider class weighting for imbalance and skip missing labels when calculating loss. Do not represent missing labels as negative examples.

## Data

- Investigate multiple public datasets for clothing, housewares and appliances, combining compatible records into an English attribute schema. Candidates include Second-Hand Fashion, Amazon Berkeley Objects, PACO and the available TudoBonus sample; access, image rights and label coverage remain to be verified for the intended use.
- Prepare a versioned combined dataset with cloud-hosted images and source-aware metadata; keep related views and duplicates grouped. Use Kaggle for experiments and training when suitable GPU resources are available, with Colab as a fallback.
- Check each dataset's license, permitted use, actual fields, labels, image quality and category coverage before use. Record the findings and any access restrictions.
- Document how labels from different datasets map to a consistent category and attribute schema. Account for missing labels and differences between datasets.
- Remove broken images and duplicates, and merge or drop rare classes when justified. Prevent variants and duplicates of a product from appearing in different splits, including across datasets where possible.
- Aim for 80/10/10 train, validation and test splits, adjusting only when justified by the data.
- If practical, photograph and label 50 to 100 real resale items as a separate test set across the supported categories. Catalog photos may be much cleaner than resale photos, so report the difference.
- Do not commit dataset images to the repository.

## Functional requirements

1. Accept a JPEG or PNG upload.
2. Identify the item or category and return applicable attributes, with confidence and up to three options where supported.
3. Flag low-confidence predictions for review using thresholds selected on validation data. Support unknown or seller-provided values where visual evidence or model support is insufficient.
4. Reject unreadable or oversized files with a clear error.
5. Let the seller enter condition and review an editable description based on supported predictions and seller-provided details; do not invent unverified claims.
6. Require one main photo and allow additional photos. Start with single-image prediction; evaluate multi-image prediction as a follow-up before relying on extra views for predictions.
7. Avoid forcing unfamiliar items into known item types. Where confidence is insufficient, request seller input; evaluate confident mistakes and unfamiliar-item handling on held-out examples.

Example response from `POST /predict` (illustrative values, not measured results):

```json
{
  "category": {"value": "apparel", "confidence": 0.93, "needs_review": false},
  "attributes": {
    "article_type": {"value": "jacket", "confidence": 0.88, "needs_review": false, "top3": []},
    "color": {"value": "blue", "confidence": 0.58, "needs_review": true, "top3": []},
    "size": {"value": null, "needs_review": true, "reason": "not established from the image"}
  },
  "model_version": "v1"
}
```

## Evaluation and success criteria

Report item/category accuracy and macro-F1, and accuracy and macro-F1 for each supported attribute, for the baseline and training stages. Evaluate on held-out data per category and, if available, the separate real-item test set. Include confusion matrices, representative failure examples, latency, and the share and accuracy of auto-accepted predictions. For a staged system, also evaluate end-to-end results including routing errors.

Accuracy targets are proposals to revisit after the baseline, not established results. Review thresholds should be chosen on validation data; do not tune on either test set.

| Measure | Proposed target |
| --- | --- |
| Item type accuracy | 85% or higher on the clean test set |
| Color accuracy | 70% or higher on the clean test set |
| Accuracy of auto-accepted predictions | 95% or higher, reported per supported field where feasible |
| Improvement over baseline | Higher macro-F1 on supported attributes, evaluated separately |

## Technical design and deliverables

**Stack:** Python, PyTorch, Hugging Face Transformers, FastAPI, Gradio. Use a free Kaggle GPU for training where available; Colab is a fallback.

**Repository:** `data/` (download and cleaning scripts), `src/` (dataset, model, train, evaluate, predict), `app/` (API and demo), `configs/`, `tests/` and `README.md`. Fix random seeds and keep settings in config files.

**Deliverables:** repository, trained weights, demo, and a 2-page report covering decisions, results, limitations and next steps.

## Build plan for the coding assistant

Work one step at a time. Explain the concepts and findings, request the user's input and approval before each next step, and run and check each milestone before proceeding.

1. Set up a Python virtual environment, with the user's choice of tooling and version.
2. Investigate candidate data sources, licenses, fields and coverage; agree on a feasible initial item and attribute schema. Download, explore and clean the selected data and show class counts.
3. Create splits and a zero-shot baseline with an evaluation script.
4. Train a model with a frozen encoder; compare against the baseline.
5. If justified, partially unfreeze or compare category-specific models; select review thresholds on validation data.
6. Build the API and demo, with basic tests.
7. If practical, test on real photos and write the report.

Do not report any number that was not produced by running the code. Explain how data, labels, training and evaluation work as the project progresses.

## Decision log

AttriLens will investigate public datasets and, if practical, use our own photos; no marketplace scraping. Record later choices and supporting results here and in `DECISIONS.md` at the end of each milestone.

| Decision | Choice | Reason | Revisit if |
| --- | --- | --- | --- |
| App name | AttriLens | Says what it does: a lens that reads attributes; trademark and domain not checked | The name is taken or Hammoq has a preference |
| Product scope | Begin with the selected clothing, housewares and appliance item types above; plan for more categories | Resale spans multiple kinds of items, and starting with a defined set makes evaluation manageable | Dataset coverage or the assignment suggests another scope |
| Attributes | Shared and category-specific, subject to image evidence and available labels | Listing fields differ by item type and some cannot be inferred visually | Dataset findings or seller needs suggest changes |
| Condition | Seller-provided; no condition or visible-wear model in the initial version | Photos can conceal defects or misrepresent condition, and cannot establish functionality | A later project has suitable evidence, data and a validated product workflow |
| Photos | One required main photo; additional photos optional | Keeps upload simple and allows useful extra views; begin with a single-image baseline | Multi-view evaluation demonstrates enough benefit to justify added complexity |
| Model | Start with a pretrained encoder and compare simple and staged approaches where feasible | Reduces data and compute needs while keeping the architecture evidence-driven | Evaluation or available resources suggest another approach |
| Data | Investigate and combine suitable public datasets into a source-aware English schema | No single source has yet been established as covering the full scope | Dataset licenses, labels or image quality are unsuitable |
| Scraping | None from marketplaces | Avoid relying on marketplace scraping or unverified permissions | A site or Hammoq gives permission or API access that allows training |
| Real-world test | Aim for 50 to 100 photos we take and label, if practical | Measures performance on resale-style photos | Hammoq supplies real item photos or collection is impractical |

**Open check before training:** verify and record each selected dataset's license and permitted use, actual fields and suitability for the intended categories.
