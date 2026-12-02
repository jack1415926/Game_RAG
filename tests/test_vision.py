import unittest
from unittest.mock import patch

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
        clues, routes, _ = self.vision.presearch(image, self.story)
        self.assertEqual(clues["image_ids"][0], aid)
        self.assertTrue(clues["character_ids"])
        self.assertTrue(clues["environment_ids"])
        self.assertIn("水闸控制杆", clues["ocr"])
        self.assertEqual(clues["line_ids"][0], "DLG_03_04_025")
        self.assertTrue(routes["ocr_dialogue"][1])

    def test_visual_description_matches_role_and_appearance_without_reference_hit(self):
        frame = Image.new("RGB", (160, 90))
        character = "CHR_MILO_005"
        environment = "ENV_FOGTIDE_BELL_CHAMBER"
        semantic = [(("environments", environment, ""), 0.9), (("characters", character, "VAR_MILO_RAIN"), 0.8)]
        with (patch("game_rag.vision.recognize", return_value=""),
              patch.object(self.vision, "image_signals", return_value=({}, semantic))):
            clues, _, _ = self.vision.presearch(frame, self.story)
        self.assertEqual(clues["image_ids"], [])
        self.assertEqual(clues["character_ids"], [character])
        self.assertEqual(clues["environment_ids"], [environment])
        self.assertEqual(len(clues["appearances"]), 1)
        appearance, = clues["appearances"]
        self.assertEqual((appearance["character_id"], appearance["variant_id"]), (character, "VAR_MILO_RAIN"))
        self.assertIn("斗篷", appearance["description"])
