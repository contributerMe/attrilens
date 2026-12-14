"""Interactive AttriLens demo with item-specific, seller-editable fields."""
from __future__ import annotations

import gradio as gr

from attrilens.attribute_rules import RULES, field_choices, fields_for
from attrilens.inference import get_predictor, get_processor, preview_preprocessed
from attrilens.background import prepare_image

OTHER = "Other / enter my own"
MAX_FIELDS = 5


def predict_image(image, use_removal, cache):
    if image is None:
        raise gr.Error("Please upload an image first.")
    try:
        prepared, cache = prepare_image(image, use_removal, cache)
        predictions = get_predictor().predict(prepared)
    except Exception as exc:
        raise gr.Error(f"Could not run the model: {exc}") from exc
    # A new photo invalidates all previous selections and draft content.
    return (gr.update(choices=predictions["item_type"] + [OTHER], value=None), predictions, cache,
            gr.update(visible=False, value=None),
            *hidden_fields(MAX_FIELDS),
            "", "", f"Prediction used: {'background removed' if use_removal else 'original image'}. Choose the correct item type.")


def preview_image(image, use_removal, cache):
    if image is None:
        raise gr.Error("Please upload an image first.")
    try:
        prepared, cache = prepare_image(image, use_removal, cache)
        return preview_preprocessed(prepared, get_processor()), prepared if use_removal else None, cache
    except Exception as exc:
        raise gr.Error(f"Could not process the image: {exc}") from exc


def reset_for_image():
    return (None, None, None, gr.update(choices=[], value=None), {},
            gr.update(visible=False, value=None), *hidden_fields(MAX_FIELDS),
            "", "", "Upload a photo, then preview or predict.")


def reset_for_mode():
    return (None, None, gr.update(choices=[], value=None), {},
            gr.update(visible=False, value=None), *hidden_fields(MAX_FIELDS),
            "", "Background setting changed. Run prediction again.")


def selected_type(item, alternate):
    return (alternate or "").strip() if item == OTHER else (item or "")


def hidden_fields(count):
    """Hide and clear each suggestion/dropdown pair."""
    updates = []
    for _ in range(count):
        updates.extend((gr.update(value="", visible=False),
                        gr.update(visible=False, choices=[], value=None)))
    return updates


def render_fields(item_type, predictions):
    fields = fields_for(item_type)
    if len(fields) > MAX_FIELDS:
        raise ValueError("Increase MAX_FIELDS to cover all rule fields")
    updates = []
    for field in fields:
        choices, suggested = field_choices(field, predictions or {})
        if suggested:
            values = ", ".join(predictions[field.model_head])
            prefix = "Experimental AI suggestions" if field.experimental else "AI suggestions"
            message = f"**{prefix} for {field.label.lower()}:** {values}"
        else:
            message = f"**{field.label}:** Choose manually — no AI suggestion available."
        updates.extend((gr.update(value=message, visible=True),
                        gr.update(label=field.label, choices=choices, value=None, visible=True)))
    updates.extend(hidden_fields(MAX_FIELDS - len(fields)))
    return updates


def on_item(item, predictions):
    alternate = gr.update(visible=item == OTHER, value=None)
    return (alternate, *render_fields(selected_type(item, None), predictions), "")


def on_alternate(item, alternate, predictions):
    return (*render_fields(selected_type(item, alternate), predictions), "")


def listing(item, alternate, *values):
    field_values, condition = values[:MAX_FIELDS], values[MAX_FIELDS]
    item_value = selected_type(item, alternate)
    if not item_value:
        raise gr.Error("Choose or enter an item type first.")
    parts = [item_value]
    for field, value in zip(fields_for(item_value), field_values):
        if value and str(value).strip():
            parts.append(f"{field.label.split(' (')[0]}: {str(value).strip()}")
    if condition and condition.strip():
        parts.append(f"Condition: {condition.strip()}")
    return " · ".join(parts)


with gr.Blocks(title="AttriLens") as demo:
    gr.Markdown("# AttriLens\nUpload a photo, confirm the item, and complete the fields that apply.")
    gr.Markdown("AI suggests item type, clothing color and pattern, plus experimental clothing neckline and appliance color. Confirm or correct every field. Appliance colors are not reliably validated beyond white.")
    predictions = gr.State({})
    background_cache = gr.State(None)
    with gr.Row():
        with gr.Column():
            image = gr.Image(type="pil", label="Product photo", sources=["upload", "clipboard"])
            use_removal = gr.Checkbox(label="Remove background (experimental)", value=False)
            gr.Markdown("Optional local cutout on a black background. Switch it on, preview it, then predict; switch it off to compare with the original. The cutout may remove parts of the item.")
            with gr.Row():
                preview_button = gr.Button("Preview model input")
                submit = gr.Button("Suggest attributes", variant="primary")
            cutout_preview = gr.Image(type="pil", label="Background-removal preview", interactive=False)
            preview = gr.Image(type="pil", label="Model input preview (224 × 224)", interactive=False)
            gr.Markdown("Preview shows the resized and center-cropped image. Pixel normalization is reversed for display. Background removal is only applied when selected above.")
            status = gr.Markdown("The first prediction loads the model and may take longer.")
        with gr.Column():
            item = gr.Radio(choices=[], label="What is the item?")
            alternate = gr.Dropdown(choices=sorted(RULES), allow_custom_value=True, label="Choose or enter the item type", visible=False)
            attribute_inputs = []
            attribute_components = []
            for i in range(MAX_FIELDS):
                suggestion = gr.Markdown(visible=False)
                dropdown = gr.Dropdown(choices=[], allow_custom_value=True, visible=False, label=f"Attribute {i+1}")
                attribute_components.extend((suggestion, dropdown))
                attribute_inputs.append(dropdown)
            condition = gr.Textbox(label="Condition (seller-provided)", placeholder="For example: Used — good")
            create = gr.Button("Create listing draft")
            draft = gr.Textbox(label="Editable listing draft", lines=3)
    gr.Markdown("Review every suggestion. The model may be wrong or unfamiliar with the item. A hidden component is not evidence it is absent; size, condition and functionality require seller input.")
    preview_button.click(preview_image, inputs=[image, use_removal, background_cache], outputs=[preview, cutout_preview, background_cache])
    image.change(reset_for_image, inputs=None, outputs=[preview, cutout_preview, background_cache,
                 item, predictions, alternate, *attribute_components, condition, draft, status])
    use_removal.input(reset_for_mode, inputs=None, outputs=[preview, cutout_preview,
                      item, predictions, alternate, *attribute_components, draft, status])
    submit.click(predict_image, inputs=[image, use_removal, background_cache], outputs=[item, predictions, background_cache, alternate, *attribute_components, condition, draft, status])
    # .input only fires for user actions; programmatic resets must not erase new suggestions.
    item.input(on_item, inputs=[item, predictions], outputs=[alternate, *attribute_components, draft])
    alternate.input(on_alternate, inputs=[item, alternate, predictions], outputs=[*attribute_components, draft])
    create.click(listing, inputs=[item, alternate, *attribute_inputs, condition], outputs=draft)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
