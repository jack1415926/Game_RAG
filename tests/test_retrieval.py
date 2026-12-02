import unittest
from unittest.mock import patch

from PIL import Image

from game_rag.corpus import Corpus, DEMO
from game_rag.evaluate import DEFAULT_CASES, evaluate
from game_rag.retrieval import Retriever
from game_rag.service import AgentLoop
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

    def test_named_character_participation_returns_only_linked_scenes(self):
        for query in ("迦朔参与过哪些场景", "迦朔在哪些场景出现过？"):
            with self.subTest(query=query):
                result = AgentLoop(self.engine).answer(query)
                self.assertEqual(result["mode"], "extractive")
                expected = {"SEC_03_04_01", "SEC_03_04_03", "SEC_03_04_04"}
                self.assertEqual(set(result["answer_section_ids"]), expected)
                self.assertEqual({scene["section_id"] for scene in result["sections"]}, expected)
                self.assertEqual({quote["speaker"] for quote in result["citations"]}, {"迦朔"})

    def test_appearance_returns_the_matched_characters_own_dialogue(self):
        for query in ("银灰色双马尾和橙色护目镜", "银灰色双马尾和橙色护目镜的人说过哪些台词？"):
            with self.subTest(query=query):
                result = AgentLoop(self.engine).answer(query)
                self.assertEqual(result["mode"], "extractive")
                self.assertEqual(result["clues"]["character_ids"][0], "CHR_SHUOYIN_002")
                self.assertEqual({quote["speaker"] for quote in result["citations"]}, {"朔音"})

    def test_reranker_cannot_evict_the_only_exact_quote_from_top_k(self):
        class ReversedReranker:
            def rank(self, query, documents):
                return list(reversed(range(len(documents))))

        models = OfflineModels()
        models.rerank = ReversedReranker()
        engine = Retriever(Corpus(), models, DEMO / "images")
        result = AgentLoop(engine).answer("水闸控制杆还在缓慢移动", limit=1)
        self.assertEqual(result["ranking"], "text_rerank")
        self.assertEqual(result["mode"], "extractive")
        self.assertEqual(result["answer_section_ids"], ["SEC_03_04_03"])
        self.assertEqual(result["citations"][0]["line_id"], "DLG_03_04_025")

    def test_evaluation_checks_final_answer_and_citations(self):
        report = evaluate(self.engine, DEFAULT_CASES)
        rows = {row["id"]: row for row in report["results"]}
        self.assertEqual(rows["restored-chamber"]["answer_mode"], "extractive")
        self.assertEqual(rows["restored-chamber"]["answer_sections"], ["SEC_03_04_04"])
        self.assertEqual(rows["unrelated-question"]["answer_mode"], "insufficient")
        self.assertEqual(rows["unrelated-question"]["citation_line_ids"], [])
        self.assertEqual(report["metrics"]["answer_accuracy"], 1)
        self.assertEqual(report["metrics"]["citation_speaker_accuracy"], 1)

    def test_without_ocr_visual_reranker_receives_image_and_scene_candidates(self):
        class Reranker:
            def rank_image(self, image, documents):
                self.request = (image, documents)
                return list(range(len(documents) - 1, -1, -1))

        models = OfflineModels()
        models.visual_rerank = Reranker()
        engine = Retriever(Corpus(), models, DEMO / "images")
        image = read_image((DEMO / "images" / "AST_03_04_007.png").read_bytes())
        with patch("game_rag.vision.recognize", return_value=""):
            result = engine.retrieve("", image)
            local = self.engine.retrieve("", image)
        self.assertEqual(result["ranking"], "visual_rerank")
        self.assertEqual(result["clues"]["ocr"], "")
        self.assertEqual([s["section_id"] for s in result["sections"]],
                         [s["section_id"] for s in reversed(local["sections"])])
        query, documents = models.visual_rerank.request
        self.assertTrue(query.startswith("data:image/jpeg;base64,"))
        self.assertTrue(any("image" in document for document in documents))
        self.assertEqual(local["ranking"], "local_image_rerank")

    def test_weak_text_does_not_borrow_an_unrelated_scene_answer(self):
        result = AgentLoop(self.engine).answer("能不能用潮位预测火星矿物的成分和飞船速度")
        self.assertTrue(result["sections"])
        self.assertEqual(result["mode"], "insufficient")
        self.assertEqual(result["evidence"], {"status": "weak", "retried": True})

    def test_clear_dense_hit_works_without_literal_tokens(self):
        class DenseIndex:
            index = True

            def search_with_scores(self, vector, limit):
                return [("SEC_03_04_02_CHILD_001", 0.92), ("SEC_03_04_03_CHILD_001", 0.54)]

        engine = Retriever(Corpus(), OfflineModels(), DEMO / "images")
        engine.story.vector = DenseIndex()
        engine.models.text = type("Embedder", (), {"embed": lambda self, texts: [[1, 0]]})()
        result = AgentLoop(engine).answer("entirely semantic paraphrase")
        self.assertEqual(result["evidence"], {"status": "supported", "retried": False})
        self.assertEqual(result["sections"][0]["section_id"], "SEC_03_04_02")

    def test_retry_recovers_a_dialogue_from_an_ocr_typo(self):
        frame = Image.new("RGB", (512, 256), "white")
        with patch("game_rag.vision.recognize", return_value="水闸控制杆还在缓蔓移动"):
            result = AgentLoop(self.engine).answer("", frame)
        self.assertEqual(result["evidence"], {"status": "supported", "retried": True})
        self.assertEqual(result["sections"][0]["section_id"], "SEC_03_04_03")
        self.assertEqual(result["citations"][0]["line_id"], "DLG_03_04_025")

    def test_conflicting_screenshot_and_question_keep_candidate_scenes(self):
        image = read_image((DEMO / "images" / "AST_03_04_006.png").read_bytes())
        result = AgentLoop(self.engine).answer("你主动取出了潮芯", image)
        self.assertEqual(result["evidence"], {"status": "conflicting", "retried": True})
        self.assertEqual(result["mode"], "insufficient")
        self.assertIn("SEC_03_04_02", [s["section_id"] for s in result["sections"]])
        self.assertIn("SEC_03_04_03", [s["section_id"] for s in result["sections"]])
