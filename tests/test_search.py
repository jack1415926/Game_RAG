import tempfile
import unittest
from pathlib import Path

from game_rag.corpus import Corpus
from game_rag.models import VectorIndex
from game_rag.search import StorySearch, fuse


class OfflineModels:
    text = visual = rerank = chat = None


class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.search = StorySearch(Corpus(), OfflineModels())

    def test_dialogue_retrieval_returns_original_quote(self):
        quote = "水闸控制杆还在缓慢移动"
        ids = fuse(self.search.routes(quote).values())
        self.assertEqual(ids[0], "SEC_03_04_03")
        citation = self.search.citations(quote, ids[:1])[0]
        sid, line = self.search.corpus.lines[citation["line_id"]]
        self.assertEqual((sid, line["text"]), (citation["section_id"], citation["text"]))
        self.assertIn(quote, citation["text"])

    def test_out_of_corpus_text_has_no_hits(self):
        self.assertEqual(fuse(self.search.routes("photosynthesis").values()), [])

    def test_faiss_persistence_and_staleness(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "local.npz"
            index = VectorIndex(path, ["a", "b"], "v1")
            index.build([[1, 0], [0, 2]])
            reloaded = VectorIndex(path, ["a", "b"], "v1")
            self.assertTrue(reloaded.load())
            self.assertEqual(reloaded.search([0, 1], 2), ["b"])
            self.assertFalse(VectorIndex(path, ["a", "b"], "v2").load())
