"""Interactive AttriLens demo; inference is shared with future API code."""
from __future__ import annotations

import gradio as gr

from attrilens.inference import get_predictor

CLOTHING = {"dress", "jacket", "jeans", "shirt", "t-shirt", "trousers"}
OTHER = "Other / enter my own"


def predict_image(image):
    if image is None:
        raise gr.Error("Please upload an image first.")
    try:
        predictions = get_predictor().predict(image)
    except Exception as exc:
        raise gr.Error(f"Could not run the model: {exc}") from exc
    # Return choices but no selection: the user confirms every field.
    return (
        gr.update(choices=predictions["item_type"] + [OTHER], value=None),
        gr.update(choices=predictions["color"] + [OTHER], value=None, visible=False),
        gr.update(choices=predictions["pattern"] + [OTHER], value=None, visible=False),
        gr.update(visible=False, value=""), gr.update(visible=False, value=""),
        gr.update(visible=False, value=""), "", "",
        "Choose the correct item type below. Suggestions are not verified facts.",
    )


def update_item(item):
    is_clothing = item in CLOTHING
    return (gr.update(visible=is_clothing, value=None), gr.update(visible=is_clothing, value=None),
            gr.update(visible=item == OTHER, value=""),
            gr.update(visible=False, value=""), gr.update(visible=False, value=""))


def toggle_custom(choice):
    return gr.update(visible=choice == OTHER, value="")


def listing(item, custom_item, color, custom_color, pattern, custom_pattern, condition):
    item_value = custom_item.strip() if item == OTHER else item
    if not item_value:
        raise gr.Error("Choose or enter an item type first.")
    parts = [item_value]
    if item in CLOTHING:
        for selected, custom in ((color, custom_color), (pattern, custom_pattern)):
            value = custom.strip() if selected == OTHER else selected
            if value:
                parts.append(value)
    if condition and condition.strip():
        parts.append(f"Condition: {condition.strip()}")
    return " · ".join(parts)


with gr.Blocks(title="AttriLens") as demo:
    gr.Markdown("# AttriLens\nUpload a photo and choose the suggestions that fit your item.")
    gr.Markdown("The model suggests 12 item types. Color and pattern suggestions were trained only on clothing; every choice is editable.")
    with gr.Row():
        with gr.Column():
            image = gr.Image(type="pil", label="Product photo", sources=["upload", "clipboard"])
            submit = gr.Button("Suggest attributes", variant="primary")
            status = gr.Markdown("The first prediction loads the model and may take longer.")
        with gr.Column():
            item = gr.Radio(choices=[], label="What is the item?")
            custom_item = gr.Textbox(label="Enter your item type", visible=False)
            color = gr.Radio(choices=[], label="Color", visible=False)
            custom_color = gr.Textbox(label="Enter a color", visible=False)
            pattern = gr.Radio(choices=[], label="Pattern", visible=False)
            custom_pattern = gr.Textbox(label="Enter a pattern", visible=False)
            condition = gr.Textbox(label="Condition (seller-provided)", placeholder="For example: Used — good")
            create = gr.Button("Create listing draft")
            draft = gr.Textbox(label="Editable listing draft", lines=3)
    gr.Markdown("**Review every suggestion.** The model always ranks known types and may be wrong on unfamiliar products. It cannot verify size, material, condition or functionality.")
    submit.click(predict_image, inputs=image,
                 outputs=[item, color, pattern, custom_item, custom_color, custom_pattern, condition, draft, status])
    item.change(update_item, inputs=item, outputs=[color, pattern, custom_item, custom_color, custom_pattern])
    color.change(toggle_custom, inputs=color, outputs=custom_color)
    pattern.change(toggle_custom, inputs=pattern, outputs=custom_pattern)
    create.click(listing, inputs=[item, custom_item, color, custom_color, pattern, custom_pattern, condition], outputs=draft)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
