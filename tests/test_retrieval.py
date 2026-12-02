import unittest

from game_rag.corpus import Corpus, DEMO
from game_rag.retrieval import Retriever
from game_rag.vision import read_image
from test_search import OfflineModels


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Retriever(Corpus(), OfflineModels(), DEMO / "images")

    def test_four_routes_and_parent_recovery(self):
        image = read_image((DEMO / "images" / "AST_03_04_006.png").read_bytes())
        result = self.engine.retrieve("水闸控制杆还在缓慢移动", image, limit=2)
        self.assertTrue(all(result["routes"].values()))
        parent = result["sections"][0]
        self.assertEqual(parent, self.engine.corpus.scenes["SEC_03_04_03"])
        self.assertTrue(any("水闸控制杆" in quote["text"] for quote in result["citations"]))
