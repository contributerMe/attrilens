import unittest

import torch
from PIL import Image
from transformers import CLIPImageProcessor

from attrilens.inference import preprocess_image, preview_preprocessed


class PreprocessingTests(unittest.TestCase):
    def test_preview_matches_the_model_tensor_with_normalization_reversed(self):
        processor = CLIPImageProcessor()
        image = Image.new('RGB', (320, 180), (30, 120, 220))
        tensor = preprocess_image(image, processor)[0]
        preview = preview_preprocessed(image, processor)
        self.assertEqual(preview.size, (224, 224))
        pixels = torch.tensor(list(preview.getdata()), dtype=torch.float32).reshape(224, 224, 3).permute(2, 0, 1) / 255
        mean = torch.tensor(processor.image_mean)[:, None, None]
        std = torch.tensor(processor.image_std)[:, None, None]
        self.assertTrue(torch.allclose((pixels - mean) / std, tensor, atol=0.02))

    def test_invalid_image_is_rejected(self):
        with self.assertRaises(ValueError):
            preprocess_image(None, CLIPImageProcessor())


if __name__ == '__main__':
    unittest.main()
