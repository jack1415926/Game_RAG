from copy import deepcopy
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from game_rag.corpus import Corpus, DEMO, ROOT, make_chunks, token_counter
from game_rag.retrieval import Retriever
from game_rag.service import AgentLoop
from test_search import OfflineModels


class ChunkTests(unittest.TestCase):
    def test_original_experiment_is_reproducible(self):
        corpus = Corpus()
        children = make_chunks(corpus)
        self.assertEqual((len(corpus.scenes), len(children), len(corpus.lines)), (4, 17, 44))
        self.assertEqual(sum(c["token_count"] for c in children), 3736)
        self.assertEqual([c["token_count"] for c in children], [
            232, 193, 234, 186, 248, 219, 187, 231, 206, 213, 229, 242, 210, 252, 241, 207, 206,
        ])
        for sid, scene in corpus.scenes.items():
            recovered, last_dialogue = [], []
            for chunk in (c for c in children if c["parent_scene_id"] == sid):
                self.assertEqual(chunk["overlap_line_ids"], last_dialogue)
                for lid in chunk["original_line_ids"]:
                    line_scene, line = corpus.lines[lid]
                    self.assertEqual(line_scene, sid)
                    recovered.append(line)
                    if line["line_type"] == "dialogue":
                        last_dialogue = [lid]
            self.assertEqual(recovered, scene["dialogues"])

    def test_independent_story_in_mixed_corpus(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            copyfile(DEMO / "fogtide.json", path / "main.json")
            copyfile(ROOT / "data/examples/character_story.json", path / "story.json")
            corpus = Corpus(path)
            engine = Retriever(corpus, OfflineModels(), DEMO / "images")
            counts = corpus.story_counts(engine.story.chunks)
            self.assertEqual((counts["main_stages"], counts["main_sections"], counts["main_chunks"]), (1, 4, 17))
            self.assertEqual((counts["character_stories"], counts["character_story_sections"]), (1, 1))
            self.assertEqual(corpus.character_stories["CS_SEFLIN_01"]["unlock"]["after_stage_id"], "STG_03_04_01")
            chunk = next(c for c in engine.story.chunks if c["source_type"] == "character_story")
            self.assertTrue(chunk["index_text"].startswith("角色故事：铃下的失物登记簿"))
            self.assertEqual(chunk["story_id"], "CS_SEFLIN_01")
            self.assertIsNone(chunk["stage_id"])
            agent = AgentLoop(engine)
            story = agent.answer("我会把失物登记簿放回码头值班室", scope="character_story")
            self.assertEqual(story["mode"], "extractive")
            self.assertEqual(story["sections"][0]["section_id"], "SEC_CHAR_SEFLIN_01")
            self.assertEqual(story["citations"][0]["line_id"], "LINE_CHAR_SEFLIN_02")
            main = agent.answer("我会把失物登记簿放回码头值班室", scope="main")
            self.assertTrue(all(scene["source_type"] == "main" for scene in main["sections"]))
            self.assertFalse(any(quote["line_id"].startswith("LINE_CHAR") for quote in main["citations"]))
            outside = agent.answer("LINE_CHAR_SEFLIN_02", scope="main")
            self.assertEqual(outside["sections"], [])
            self.assertEqual(agent.answer("朔音", scope="character_story")["clues"]["character_ids"], [])
            with patch("game_rag.vision.recognize", return_value="朔音 水闸廊道"):
                screenshot = agent.answer("", Image.new("RGB", (64, 64), "white"), scope="character_story")
            self.assertEqual(screenshot["clues"]["character_ids"], [])
            self.assertEqual(screenshot["clues"]["environment_ids"], [])

    def test_long_scene_uses_a_bounded_candidate_window_and_preserves_records(self):
        corpus = Corpus()
        sid = "SEC_03_04_03"
        scene = deepcopy(corpus.scenes[sid])
        corpus.scenes = {sid: scene}
        sample = scene["dialogues"]
        scene["dialogues"] = [
            dict(sample[i % len(sample)], line_id=f"line-{i}", sequence_no=i) for i in range(200)
        ]
        scene["dialogues"][100]["text"] *= 12
        measured = Mock(wraps=token_counter())
        chunks = make_chunks(corpus, measured)
        self.assertLess(measured.call_count, 1500)
        recovered = [lid for chunk in chunks for lid in chunk["original_line_ids"]]
        self.assertEqual(recovered, [line["line_id"] for line in scene["dialogues"]])


if __name__ == "__main__":
    unittest.main()
