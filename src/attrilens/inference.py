"""Load the trained multi-task head and the pinned CLIP image encoder."""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

import torch
from torch import nn
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "multitask-appliance-v1"


class MultiHead(nn.Module):
    """Architecture and parameter names match the Kaggle training script."""

    def __init__(self, config: dict):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(config["embedding_dim"], config["shared_hidden_dim"]),
            nn.ReLU(),
            nn.Dropout(config["dropout"]),
        )
        self.heads = nn.ModuleDict({
            name: nn.Linear(config["shared_hidden_dim"], len(labels))
            for name, labels in config["labels"].items()
        })

    def forward(self, features):
        shared = self.shared(features)
        return {name: head(shared) for name, head in self.heads.items()}


def preprocess_image(image: Image.Image, processor) -> torch.Tensor:
    """Return the exact normalized pixel tensor used for model inference."""
    if not isinstance(image, Image.Image):
        raise ValueError("Please upload a readable image.")
    return processor(images=image.convert("RGB"), return_tensors="pt")["pixel_values"]


def preview_preprocessed(image: Image.Image, processor) -> Image.Image:
    """Display the processed tensor with normalization reversed for human viewing."""
    pixels = preprocess_image(image, processor)[0].detach().cpu()
    image_processor = getattr(processor, "image_processor", processor)
    if image_processor.do_normalize:
        mean = torch.tensor(image_processor.image_mean, dtype=pixels.dtype)[:, None, None]
        std = torch.tensor(image_processor.image_std, dtype=pixels.dtype)[:, None, None]
        pixels = pixels * std + mean
    if not image_processor.do_rescale:
        pixels = pixels / 255.0
    display = (pixels.clamp(0, 1).permute(1, 2, 0) * 255).round().to(torch.uint8).numpy()
    return Image.fromarray(display)


@lru_cache(maxsize=1)
def get_processor():
    """Reuse the pinned processor for preview and inference."""
    config = json.loads((MODEL_DIR / "model-config.json").read_text(encoding="utf-8"))
    return CLIPProcessor.from_pretrained(config["encoder"], revision=config["encoder_revision"])


class Predictor:
    def __init__(self, model_dir: Path = MODEL_DIR):
        self.config = json.loads((model_dir / "model-config.json").read_text(encoding="utf-8"))
        encoder, revision = self.config["encoder"], self.config["encoder_revision"]
        self.processor = (get_processor() if model_dir == MODEL_DIR
                          else CLIPProcessor.from_pretrained(encoder, revision=revision))
        self.encoder = CLIPModel.from_pretrained(encoder, revision=revision).eval()
        self.head = MultiHead(self.config)
        # Load only tensor weights from our saved checkpoint, not arbitrary pickle objects.
        weights = torch.load(model_dir / "multitask-head.pt", map_location="cpu", weights_only=True)
        self.head.load_state_dict(weights, strict=True)
        self.head.eval()

    def predict(self, image: Image.Image, top_k: int = 3) -> dict[str, list[str]]:
        if not isinstance(image, Image.Image):
            raise ValueError("Please upload a readable image.")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        # Match training: RGB conversion, pinned processor and L2-normalized CLIP features.
        pixel_values = preprocess_image(image, self.processor)
        with torch.inference_mode():
            features = self.encoder.get_image_features(pixel_values=pixel_values)
            features = features / features.norm(dim=-1, keepdim=True)
            logits = self.head(features)
        return {
            field: [self.config["labels"][field][index] for index in
                    values[0].topk(min(top_k, len(self.config["labels"][field]))).indices.tolist()]
            for field, values in logits.items()
        }


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    """Load once per process; first call downloads the pinned encoder if needed."""
    return Predictor()
