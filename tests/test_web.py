from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from game_rag.corpus import DEMO
from game_rag.models import ModelError
from game_rag.web import REQUEST_LIMIT, create_app


class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = patch.dict("os.environ", {
            key: "" for key in (
                "TEXT_EMBED_URL", "TEXT_EMBED_MODEL", "VISUAL_EMBED_URL", "VISUAL_EMBED_MODEL",
                "RERANK_URL", "RERANK_MODEL", "VISUAL_RERANK_URL", "VISUAL_RERANK_MODEL",
                "CHAT_URL", "CHAT_MODEL", "TEXT_TOKENIZER_PATH",
            )
        })
        cls.env.start()
        cls.addClassCleanup(cls.env.stop)
        cls.client = cls.enterClassContext(TestClient(create_app(DEMO, DEMO / "images")))

    def test_health_and_offline_query(self):
        health = self.client.get("/api/health").json()
        self.assertEqual((health["sections"], health["chunks"]), (4, 17))
        self.assertFalse(health["text_vector"])
        self.assertEqual((health["main_stages"], health["character_stories"]), (1, 0))
        result = self.client.post("/api/query", data={
            "question": "你主动取出了潮芯",
        }).json()
        self.assertEqual(result["mode"], "extractive")
        self.assertEqual(result["sections"][0]["section_id"], "SEC_03_04_02")
        self.assertEqual(result["citations"][0]["line_id"], "DLG_03_04_014")
        lookup = self.client.post("/api/query", data={"question": "DLG_03_04_025"})
        self.assertEqual(lookup.status_code, 200)
        self.assertEqual(lookup.json()["citations"][0]["line_id"], "DLG_03_04_025")
        self.assertEqual(self.client.get("/api/character-stories").json(), [])
        scoped = self.client.post("/api/query", data={"question": "潮芯", "scope": "character_story"}).json()
        self.assertEqual(scoped["sections"], [])
        self.assertEqual(scoped["scope"], "character_story")

    def test_image_only_query(self):
        image = self.client.get("/api/demo/dialogue")
        self.assertEqual(image.status_code, 200)
        self.assertTrue(image.headers["content-type"].startswith("image/png"))
        response = self.client.post("/api/query", files={"image": ("scene.png", image.content, "image/png")})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["sections"][0]["section_id"], "SEC_03_04_03")
        self.assertIn("水闸控制杆", response.json()["clues"]["ocr"])
        self.assertEqual(response.json()["citations"][0]["line_id"], "DLG_03_04_025")

    def test_embedding_limit_keeps_the_query_available(self):
        engine = self.client.app.state.engine
        unavailable = SimpleNamespace(embed=Mock(side_effect=ModelError("TEXT_EMBED returned HTTP 429")))
        query = {"question": "水闸控制杆还在缓慢移动"}
        with patch.object(engine.story, "vector", SimpleNamespace(index=True)), patch.object(engine.models, "text", unavailable):
            response = self.client.post("/api/query", data=query)
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["embedding_fallbacks"], {"text_to_text": "TEXT_EMBED returned HTTP 429"})
        self.assertEqual(result["citations"][0]["line_id"], "DLG_03_04_025")
        self.assertEqual(self.client.post("/api/query", data=query).json()["embedding_fallbacks"], {})

    def test_invalid_and_unsupported_requests(self):
        self.assertEqual(self.client.post("/api/query").status_code, 422)
        self.assertEqual(self.client.post("/api/query", files={"image": ("bad.png", b"No image")}).status_code, 422)
        self.assertEqual(self.client.post("/api/query", content=b"x" * (REQUEST_LIMIT + 1)).status_code, 413)
        self.assertEqual(self.client.get("/api/assets/missing").status_code, 404)
        response = self.client.post("/api/query", data={"question": "photosynthesis"})
        self.assertEqual(response.json()["mode"], "insufficient")
