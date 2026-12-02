from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest

from game_rag.corpus import Corpus, DEMO, ROOT, make_chunks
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


if __name__ == "__main__":
    unittest.main()
