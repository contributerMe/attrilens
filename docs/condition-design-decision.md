# Design decision: seller-provided condition

## Context

Condition is important in a resale listing, but a photograph is incomplete evidence. Lighting, camera angle, editing, image quality and hidden surfaces can conceal wear or make an item look better or worse than it is. A photo cannot establish whether an appliance or other product works. Catalog datasets such as Amazon Berkeley Objects also do not provide the used-item condition labels needed for this task.

## Decision

For the initial version, the seller provides condition for every product category. The model will not predict an overall condition grade or visible wear, including stains, chips or scratches. The seller can optionally describe defects, and reviews the listing before using it.

Focus model training on item type and color, with category-specific visible attributes such as pattern, shape or style considered only when appropriate labels and evaluation data are available. Brand, size and material are seller-provided unless a visible label can be read reliably. The app can produce an editable description from supported model predictions and seller-provided information, without inventing unverified facts.

## Tradeoffs

- **Trust and scope:** avoiding an image-based condition judgment reduces unsupported claims and simplifies training and evaluation, especially for housewares without suitable labels.
- **Seller effort:** the seller must inspect the item and enter condition; the app will not automatically identify or flag damage.
- **Incomplete evidence:** seller-provided condition is still a claim supplied by the seller, not a guarantee of quality or functionality. The app should not present it as independently verified.
- **Training data:** useful secondhand clothing condition labels remain available for future research, but will not be used as prediction targets in this version. Product recognition still needs evaluation on real resale photos, not just clean catalog images.

## Revisit

Consider visual wear assistance later only if there is a clear seller need, appropriately labeled examples across the relevant categories and photo conditions, and evaluation showing that the feature helps without overstating what an image proves. Any such change requires a separate product decision and seller-review workflow.
