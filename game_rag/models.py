"""Optional HTTP model adapters and local FAISS indexes."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

import httpx
import numpy as np
from dotenv import load_dotenv

from .corpus import ROOT


class ModelError(RuntimeError):
    pass


class Endpoint:
    def __init__(self, name, client):
        self.url = os.getenv(f"{name}_URL", "").strip()
        self.model = os.getenv(f"{name}_MODEL", "").strip()
        self.key = os.getenv(f"{name}_API_KEY", "").strip()
        self.name, self.client = name, client
        if bool(self.url) != bool(self.model):
            raise ValueError(f"Set both {name}_URL and {name}_MODEL, or leave both blank")
        if self.url and (urlsplit(self.url).scheme not in {"http", "https"} or not urlsplit(self.url).hostname):
            raise ValueError(f"Invalid {name}_URL")

    def __bool__(self):
        return bool(self.url)

    def post(self, **payload):
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        try:
            response = self.client.post(self.url, headers=headers, json={"model": self.model, **payload})
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            raise ModelError(f"{self.name} returned HTTP {exc.response.status_code}") from exc
        except (httpx.RequestError, ValueError) as exc:
            raise ModelError(f"{self.name} response unavailable") from exc

    def embed(self, texts):
        response = self.post(input=texts)
        try:
            rows = sorted(response["data"], key=lambda row: row["index"])
            if [row["index"] for row in rows] != list(range(len(texts))):
                raise ValueError("embedding indexes do not match inputs")
            return [row["embedding"] for row in rows]
        except (TypeError, KeyError, ValueError) as exc:
            raise ModelError(f"{self.name} returned invalid embeddings") from exc

    def rank(self, query, documents):
        response = self.post(query=query, documents=documents, top_n=len(documents))
        return self.rank_indexes(response, len(documents))

    def rank_image(self, image, documents):
        response = self.post(
            input={"query": {"image": image}, "documents": documents},
            parameters={"top_n": len(documents)},
        )
        return self.rank_indexes(response.get("output", {}) if isinstance(response, dict) else {}, len(documents))

    def rank_indexes(self, response, count):
        try:
            indexes = [row["index"] for row in response["results"]]
            if (any(type(index) is not int for index in indexes)
                    or sorted(indexes) != list(range(count))):
                raise ValueError("rerank indexes do not match inputs")
            return indexes
        except (TypeError, KeyError, ValueError) as exc:
            raise ModelError(f"{self.name} returned invalid ranking") from exc


class Models:
    def __init__(self):
        load_dotenv(ROOT / ".env")
        self.client = httpx.Client(timeout=httpx.Timeout(40, connect=5))
        try:
            self.text = Endpoint("TEXT_EMBED", self.client)
            self.visual = Endpoint("VISUAL_EMBED", self.client)
            self.rerank = Endpoint("RERANK", self.client)
            self.visual_rerank = Endpoint("VISUAL_RERANK", self.client)
            self.chat = Endpoint("CHAT", self.client)
        except ValueError:
            self.client.close()
            raise
        self.index_dir = Path(os.getenv("GAME_RAG_INDEX_DIR") or ROOT / "artifacts" / "indexes")

    def close(self):
        self.client.close()


class VectorIndex:
    """Persist the index and its corpus fingerprint together through atomic replacement."""
    def __init__(self, path, ids, fingerprint):
        self.path = path
        self.ids = list(ids)
        self.signature = hashlib.sha256(json.dumps(
            [self.ids, fingerprint], ensure_ascii=False, sort_keys=True
        ).encode()).hexdigest()
        self.index = None

    @staticmethod
    def matrix(vectors):
        import faiss

        try:
            matrix = np.ascontiguousarray(vectors, dtype=np.float32)
            if (matrix.ndim != 2 or not matrix.shape[1] or not np.isfinite(matrix).all()
                    or np.any(np.linalg.norm(matrix, axis=1) == 0)):
                raise ValueError("invalid vector matrix")
        except (TypeError, ValueError, OverflowError) as exc:
            raise ModelError("Invalid embedding vectors") from exc
        faiss.normalize_L2(matrix)
        return matrix

    def build(self, vectors):
        import faiss

        matrix = self.matrix(vectors)
        if len(matrix) != len(self.ids):
            raise ModelError("Embedding count differs from index document count")
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.path.parent, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            with temporary.open("wb") as stream:
                np.savez(stream, signature=self.signature, index=faiss.serialize_index(index))
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)
        self.index = index

    def load(self):
        import faiss

        if not self.path.exists():
            return False
        with np.load(self.path, allow_pickle=False) as data:
            if data["signature"].item() != self.signature:
                return False
            index = faiss.deserialize_index(data["index"])
        if index.ntotal != len(self.ids):
            raise ValueError(f"Unexpected FAISS row count in {self.path.name}")
        self.index = index
        return True

    def search(self, vector, limit):
        return [key for key, _ in self.search_with_scores(vector, limit)]

    def search_with_scores(self, vector, limit):
        matrix = self.matrix([vector])
        if matrix.shape[1] != self.index.d:
            raise ModelError("Query and index embedding dimensions differ")
        scores, rows = self.index.search(matrix, min(limit, len(self.ids)))
        return [(self.ids[row], float(score)) for score, row in zip(scores[0], rows[0])
                if row >= 0 and score > 0]
