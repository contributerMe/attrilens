# Draft: category-specific listing attributes

This is a proposal for discussion, not a list of attributes the model can already predict. The app, labels and descriptions use English. After agreeing on the schema, inspect each candidate dataset's actual labels, image coverage and terms before choosing prediction targets. Test predictions on unseen resale-style photos.

## Initial working scope

| Category | Initial item types | Candidate predictions |
| --- | --- | --- |
| Clothing | T-shirts, shirts, jackets, jeans, trousers, dresses | Listing department, item type, color, pattern, visible style such as denim, neckline and fit |
| Housewares | Mugs, bowls, plates, pans | Item type, color, pattern, visible material, transparency and components such as a handle |
| Household appliances | Microwaves, washing machines, refrigerators, blenders | Item type, color, visible configuration and components; brand if a label can be read reliably |

These are working product targets, not confirmed model capabilities. Check dataset coverage and visual predictability for each field before including it in training. The seller provides condition and reviews an editable English description, and supplies or confirms details that cannot be reliably inferred.

## Structure

All items share a small set of listing fields, and each category adds attributes relevant to its products. Hierarchical classification can provide a category, subcategory and specific item type; some fields can have multiple values. Missing, uncertain or inapplicable fields must not be invented.

The source of each value matters: a model may suggest values supported by images, the seller may enter or correct any value, and readable labels or tags may provide additional evidence if a reliable text-reading feature is added. Attribute availability in a dataset does not prove that an image can reveal it.

## Shared fields

| Field | Example | Intended source |
| --- | --- | --- |
| Category | Clothing; Housewares; Appliances | Model suggestion, subject to evaluation |
| Subcategory | Outerwear; Cookware; Kitchen appliances | Model suggestion, subject to evaluation |
| Item type | Jacket; Mug; Microwave | Model suggestion, subject to evaluation |
| Color | Blue; Black and silver | Model suggestion, subject to evaluation; multiple values allowed |
| Brand | Brand name | Seller input, or reliable reading of a visible label if supported |
| Condition | Seller's assessment | Seller input; no condition or wear prediction in the initial version |
| Description | Editable English listing description | Draft from supported predictions and seller-provided details, with seller review |

## Clothing and accessories

| Candidate field | Examples | Considerations |
| --- | --- | --- |
| Listing department | Men; Women; Unisex; Kids | Seller can correct; a listing category, not a fact about who can wear the item |
| Item type | Jacket; Jeans; T-shirt; Handbag | Depends on taxonomy and examples per class |
| Pattern | Solid; Striped; Floral; Checkered | Allow unknown and multiple labels if relevant |
| Visible fabric or style cue | Denim; Knit | A visual suggestion is not verified fiber composition |
| Sleeve length | Long sleeve; Short sleeve; Sleeveless | Applies only to suitable garments and visible views |
| Neckline or collar | Crew neck; V-neck; Collared | Applies only where visible and relevant |
| Fit | Regular; Relaxed; Slim | May be ambiguous without a label or worn view; test before supporting |
| Closure | Buttons; Zip; Pullover | Applies only where visible and relevant |
| Size | M; 32; Shoe size | Seller input or reliable tag reading |
| Fiber composition | Cotton; Polyester blend | Seller input or reliable label reading; exact composition may not be visible |

Illustrative listing: Clothing → Men → Jacket → Blue → Denim → Solid → Long sleeve. Not every image supports every field.

## Housewares and cookware

| Candidate field | Examples | Considerations |
| --- | --- | --- |
| Item type | Mug; Bowl; Pan; Plate | Depends on examples per class |
| Pattern or decoration | Solid; Floral; Striped | Relevant when visible and labeled |
| Shape | Round; Rectangular | Applies only to meaningful, visible distinctions |
| Material | Ceramic; Glass; Metal | Candidate suggestion where labels and evaluation support it; visual appearance can mislead |
| Transparency | Opaque; Transparent; Translucent | Relevant to suitable items such as glassware |
| Visible components | Handle; Lid; Spout | A hidden component is not evidence it is absent |
| Finish | Matte; Glossy | Candidate only if dataset labels are suitable and reliable |
| Capacity or dimensions | 350 ml; 24 cm | Seller input or reliable label reading |

## Household appliances

| Candidate field | Examples | Considerations |
| --- | --- | --- |
| Item type | Microwave; Washing machine; Blender | Depends on examples per class |
| Product configuration | Front-load; Top-load; Countertop | Candidate where visible and sufficiently labeled |
| Visible components | Door; Control panel; Handle | A hidden component is not evidence it is absent |
| Finish | Matte; Glossy; Brushed | Candidate if supported by data; color and material labels can overlap |
| Model number | Model identifier | Seller input or reliable label reading |
| Voltage, power and capacity | 230 V; 900 W; 20 L | Seller input or reliable label reading |
| Functionality | Working; Untested | Seller input; cannot be verified from an ordinary photograph |

## One or multiple images

Require one clear main photo of a single reasonably visible item, including photos with real-world backgrounds, and allow the seller to add more. Start with a single-image prediction baseline; compare it with multi-image prediction when appropriate data is available and use the results to decide whether the added model complexity is worthwhile. Multiple views may make some attributes visible but do not establish hidden details or functional condition. Keep every view of an item in the same train, validation or test split.

## Dataset coverage check — next step

For each agreed field and candidate source, record the label definition, number of labeled items and distinct images, class balance, missing values, image suitability, language and applicable terms. Distinguish image-level and item-level annotations; evaluate on seller-style photos. Map compatible labels into a shared English schema, retaining source and original item ID. Decide which fields to train only after this inspection.
