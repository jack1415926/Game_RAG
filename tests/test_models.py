import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx
from PIL import Image

from game_rag.corpus import Corpus, DEMO
from game_rag.models import Endpoint, ModelError
from game_rag.retrieval import Retriever
from game_rag.service import AgentLoop
from game_rag.vision import Vision, read_image
from test_search import OfflineModels


class ModelContractTests(unittest.TestCase):
    def test_build_and_query_both_vector_indexes_with_mock_endpoints(self):
        modalities = set()

        def respond(request):
            payload = json.loads(request.content)
            if request.url.path == "/embeddings":
                return httpx.Response(200, json={"data": [
                    {"index": i, "embedding": [1, 1]} for i, _ in enumerate(payload["input"])
                ]})
            contents = payload["input"]["contents"]
            for item in contents:
                modalities.update(item)
                if "image" in item:
                    self.assertTrue(item["image"].startswith("data:image/jpeg;base64,"))
            return httpx.Response(200, json={"output": {"embeddings": [
                {"index": i, "embedding": [1, 1]} for i, _ in enumerate(contents)
            ]}})

        config = {
            "TEXT_EMBED_URL": "https://example.test/embeddings", "TEXT_EMBED_MODEL": "text",
            "VISUAL_EMBED_URL": "https://example.test/vision", "VISUAL_EMBED_MODEL": "vision",
        }
        with (TemporaryDirectory() as directory, patch.dict("os.environ", config),
              httpx.Client(transport=httpx.MockTransport(respond)) as client):
            corpus = Corpus()
            images = DEMO / "images"
            models = SimpleNamespace(text=Endpoint("TEXT_EMBED", client),
                                     visual=Endpoint("VISUAL_EMBED", client),
                                     index_dir=Path(directory), rerank=None, chat=None)
            engine = Retriever(corpus, models, images, load_index=False)
            self.assertEqual(engine.story.build_index(), 26)
            self.assertEqual(engine.vision.build_index(), 29)
            engine = Retriever(corpus, models, images)
            frame = read_image((images / "AST_03_04_006.png").read_bytes())
            result = engine.retrieve("水闸控制杆还在缓慢移动", frame)
            self.assertTrue(result["capabilities"]["text_vector"])
            self.assertTrue(result["capabilities"]["visual_vector"])
            self.assertEqual(modalities, {"text", "image"})
            self.assertEqual(result["sections"][0]["section_id"], "SEC_03_04_03")
            self.assertEqual(result["embedding_fallbacks"], {})

    def test_query_embeddings_fall_back_without_disabling_loaded_indexes(self):
        failures = {"/embeddings": None, "/vision": None}

        def respond(request):
            failure = failures[request.url.path]
            if failure == "limit":
                return httpx.Response(429)
            if failure == "timeout":
                raise httpx.ReadTimeout("test timeout", request=request)
            body = json.loads(request.content)
            vector = [1, 1, 1] if failure == "dimension" else [1, 1]
            if request.url.path == "/embeddings":
                return httpx.Response(200, json={"data": [
                    {"index": i, "embedding": vector} for i, _ in enumerate(body["input"])
                ]})
            return httpx.Response(200, json={"output": {"embeddings": [
                {"index": i, "embedding": vector} for i, _ in enumerate(body["input"]["contents"])
            ]}})

        config = {
            "TEXT_EMBED_URL": "https://example.test/embeddings", "TEXT_EMBED_MODEL": "text",
            "VISUAL_EMBED_URL": "https://example.test/vision", "VISUAL_EMBED_MODEL": "vision",
        }
        with (TemporaryDirectory() as directory, patch.dict("os.environ", config),
              httpx.Client(transport=httpx.MockTransport(respond)) as client):
            models = SimpleNamespace(text=Endpoint("TEXT_EMBED", client), visual=Endpoint("VISUAL_EMBED", client),
                                     index_dir=Path(directory), rerank=None, chat=None)
            engine = Retriever(Corpus(), models, DEMO / "images", load_index=False)
            engine.story.build_index()
            engine.vision.build_index()
            agent = AgentLoop(engine)
            query = "水闸控制杆还在缓慢移动"
            blank = Image.new("RGB", (64, 64), "white")
            routes = {"text_to_text", "text_to_image", "ocr_to_text", "image_to_image"}
            for failure, reason in (
                ("limit", "HTTP 429"),
                ("timeout", "response unavailable"),
                ("dimension", "embedding dimensions differ"),
            ):
                with self.subTest(failure=failure), patch("game_rag.vision.recognize", return_value=query):
                    failures.update(dict.fromkeys(failures, failure))
                    result = agent.answer(query, blank)
                    self.assertEqual(set(result["embedding_fallbacks"]), routes)
                    self.assertTrue(all(reason in message for message in result["embedding_fallbacks"].values()))
                    self.assertEqual(result["answer_section_ids"], ["SEC_03_04_03"])
                    self.assertEqual(result["citations"][0]["line_id"], "DLG_03_04_025")

            failures.update(dict.fromkeys(failures, "limit"))
            with patch("game_rag.vision.recognize", return_value=query):
                ocr = agent.answer("", blank)
            self.assertEqual(ocr["answer_section_ids"], ["SEC_03_04_03"])
            self.assertEqual(set(ocr["embedding_fallbacks"]), {"ocr_to_text", "image_to_image"})

            photo = read_image((DEMO / "images/AST_03_04_007.png").read_bytes())
            with patch("game_rag.vision.recognize", return_value=""):
                visual = agent.answer("", photo)
            self.assertEqual(visual["answer_section_ids"], ["SEC_03_04_04"])
            self.assertEqual(visual["images"][0]["asset_id"], "AST_03_04_007")
            self.assertEqual(set(visual["embedding_fallbacks"]), {"image_to_image"})

            portrait = agent.answer("瑟芙琳在潮汐钟室，深海绿色长发与礼仪外套的角色立绘")
            self.assertEqual(portrait["images"][0]["asset_id"], "AST_03_04_004")
            self.assertEqual(set(portrait["embedding_fallbacks"]), {"text_to_text", "text_to_image"})

            with self.assertRaisesRegex(ModelError, "TEXT_EMBED returned HTTP 429"):
                engine.story.build_index()
            with self.assertRaisesRegex(ModelError, "VISUAL_EMBED returned HTTP 429"):
                engine.vision.build_index()

            failures["/embeddings"] = None
            self.assertEqual(set(agent.answer(query)["embedding_fallbacks"]), {"text_to_image"})
            failures["/vision"] = None
            self.assertEqual(agent.answer(query)["embedding_fallbacks"], {})

    def test_generated_answer_cannot_publish_unknown_citation(self):
        class Chat:
            def __init__(self):
                self.line = "DLG_03_04_014"
                self.answer = "瑟芙琳现身后承认，自己曾主动取出潮芯，因为系统连续发出了与真实潮位不符的信号"

            def post(self, **payload):
                return {"choices": [{"message": {"content": json.dumps({
                    "answer": f"{self.answer} [{self.line}]",
                    "line_ids": [self.line],
                })}}]}

        models = OfflineModels()
        models.chat = Chat()
        agent = AgentLoop(Retriever(Corpus(), models, DEMO / "images"))
        valid = agent.answer("谁主动取出了潮芯？")
        self.assertEqual(valid["mode"], "generated")
        self.assertEqual(valid["citations"][0]["line_id"], "DLG_03_04_014")
        models.chat.line = "FABRICATED"
        invalid = agent.answer("谁主动取出了潮芯？")
        self.assertEqual(invalid["mode"], "extractive")
        self.assertNotIn("FABRICATED", invalid["answer"])
        models.chat.line = "DLG_03_04_014"
        for text in ("迦朔主动取出了潮芯", "证据不足，无法确定是谁取出潮芯", "先别把潮芯装回去"):
            with self.subTest(text=text):
                models.chat.answer = text
                rejected = agent.answer("谁主动取出了潮芯？")
                self.assertEqual(rejected["mode"], "extractive")
                self.assertNotIn(text, rejected["answer"])

    def test_api_contracts(self):
        def respond(request):
            payload = json.loads(request.content)
            if request.url.path == "/embeddings":
                self.assertEqual(payload["input"], ["a", "b"])
                return httpx.Response(200, json={"data": [
                    {"index": 1, "embedding": [0, 1]}, {"index": 0, "embedding": [1, 0]},
                ]})
            if request.url.path == "/reranks":
                self.assertEqual(payload["top_n"], 2)
                return httpx.Response(200, json={"results": [{"index": 1}, {"index": 0}]})
            if request.url.path == "/vision":
                self.assertEqual(payload["input"], {"contents": [{"text": "bell chamber"}]})
                return httpx.Response(200, json={"output": {"embeddings": [{"index": 0, "embedding": [1, 2]}]}})
            if request.url.path == "/visual-rerank":
                self.assertEqual(payload["input"]["query"], {"image": "data:image/jpeg;base64,YQ=="})
                self.assertEqual(payload["parameters"]["top_n"], 2)
                return httpx.Response(200, json={"output": {"results": [{"index": 1}, {"index": 0}]}})
            return httpx.Response(429)

        config = {
            "TEXT_EMBED_URL": "https://example.test/embeddings", "TEXT_EMBED_MODEL": "text",
            "RERANK_URL": "https://example.test/reranks", "RERANK_MODEL": "rerank",
            "VISUAL_EMBED_URL": "https://example.test/vision", "VISUAL_EMBED_MODEL": "vision",
            "CHAT_URL": "https://example.test/chat", "CHAT_MODEL": "chat",
            "VISUAL_RERANK_URL": "https://example.test/visual-rerank", "VISUAL_RERANK_MODEL": "visual",
        }
        with patch.dict("os.environ", config), httpx.Client(transport=httpx.MockTransport(respond)) as client:
            self.assertEqual(Endpoint("TEXT_EMBED", client).embed(["a", "b"]), [[1, 0], [0, 1]])
            self.assertEqual(Endpoint("RERANK", client).rank("a", ["a", "b"]), [1, 0])
            self.assertEqual(Endpoint("VISUAL_RERANK", client).rank_image(
                "data:image/jpeg;base64,YQ==", [{"text": "a"}, {"text": "b"}]), [1, 0])
            models = SimpleNamespace(visual=Endpoint("VISUAL_EMBED", client), index_dir=Path("artifacts"))
            vision = Vision(Corpus(), models, directory="artifacts/no-reference-images")
            self.assertEqual(vision.embed([{"text": "bell chamber"}]), [[1, 2]])
            with self.assertRaisesRegex(ModelError, "CHAT returned HTTP 429"):
                Endpoint("CHAT", client).post(messages=[])
