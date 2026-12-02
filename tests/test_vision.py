import unittest

from PIL import Image

from game_rag.corpus import Corpus, DEMO
from game_rag.search import StorySearch
from game_rag.vision import Vision, read_image
from test_search import OfflineModels


class VisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.story = StorySearch(Corpus(), OfflineModels())
        cls.vision = Vision(cls.story.corpus, OfflineModels())

    def test_non_image_rejected(self):
        with self.assertRaises(ValueError):
            read_image(b"not an image")

    def test_rescaled_screenshot_recovers_image_ocr_and_candidates(self):
        aid = "AST_03_04_006"
        image = read_image((DEMO / "images" / f"{aid}.png").read_bytes())
        image = image.resize((800, 450), Image.Resampling.LANCZOS)
        clues = self.vision.presearch(image, self.story)
        self.assertEqual(clues["image_ids"][0], aid)
        self.assertTrue(clues["character_ids"])
        self.assertTrue(clues["environment_ids"])
        self.assertIn("水闸控制杆", clues["ocr"])
