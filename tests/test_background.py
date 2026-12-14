import unittest
from unittest.mock import patch

from PIL import Image
from attrilens.background import prepare_image


class BackgroundTests(unittest.TestCase):
    def test_original_path_does_not_call_removal(self):
        image = Image.new('RGB', (3, 3), 'red')
        with patch('attrilens.background.remove_background') as remove:
            result, cache = prepare_image(image, False)
        self.assertIs(result, image)
        self.assertIsNone(cache)
        remove.assert_not_called()

    def test_cutout_cached_for_same_image_and_invalidated_for_new_image(self):
        first = Image.new('RGB', (3, 3), 'red')
        second = Image.new('RGB', (3, 3), 'blue')
        with patch('attrilens.background.remove_background', side_effect=lambda image: image.copy()) as remove:
            result, cache = prepare_image(first, True)
            again, cache = prepare_image(first.copy(), True, cache)
            self.assertIs(result, again)
            self.assertEqual(remove.call_count, 1)
            prepare_image(second, True, cache)
            self.assertEqual(remove.call_count, 2)


if __name__ == '__main__':
    unittest.main()
