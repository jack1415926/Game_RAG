"""Image retrieval, candidate expansion and offline Chinese OCR."""
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
from io import BytesIO
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image, ImageOps

from .corpus import DEMO
from .models import ModelError, VectorIndex
from .search import BM25, fuse, ranked


IMAGE_LIMIT = 8 * 1024 * 1024
IMAGE_FORMATS = {"PNG", "JPEG", "WEBP"}


def read_image(data):
    if len(data) > IMAGE_LIMIT:
        raise ValueError("图片超过 8 MiB")
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in IMAGE_FORMATS or getattr(image, "n_frames", 1) != 1:
                raise ValueError("请上传单帧 PNG、JPEG 或 WebP 图片")
            if image.width * image.height > 12_000_000:
                raise ValueError("图片超过 1,200 万像素")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("无法读取图片，请检查格式和文件是否完整") from exc


def data_uri(image):
    image = image.copy()
    image.thumbnail((1600, 1600))
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + b64encode(buffer.getvalue()).decode("ascii")


def preview_features(image):
    return np.asarray(image.resize((16, 12), Image.Resampling.LANCZOS), dtype=np.float32) / 255


@lru_cache(maxsize=1)
def ocr_engine():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)


ocr_lock = Lock()


def recognize(image):
    image = image.copy()
    image.thumbnail((1800, 1800))
    with ocr_lock:
        rows, _ = ocr_engine()(np.asarray(image)[:, :, ::-1].copy(), use_cls=False)
    return "\n".join(row[1] for row in rows or [] if row[2] >= 0.55)


class Vision:
    def __init__(self, corpus, models, directory=DEMO / "images", load_index=True):
        self.corpus, self.models = corpus, models
        self.paths, self.features, self.captions, hashes = {}, {}, {}, {}
        for path in sorted(Path(directory).glob("*")):
            if (path.suffix.lower() not in {".png", ".jpeg", ".jpg", ".webp"}
                    or path.stem not in corpus.assets or not path.is_file()):
                continue
            aid = path.stem
            if aid in self.paths:
                raise ValueError(f"Multiple image files for {aid}")
            raw = path.read_bytes()
            self.features[aid] = preview_features(read_image(raw))
            self.paths[aid] = path
            hashes[aid] = hashlib.sha256(raw).hexdigest()
            asset = corpus.assets[aid]
            env = corpus.environments[asset["environment_id"]]
            characters = []
            for cid in asset["character_ids"]:
                char = corpus.characters[cid]
                characters.extend([char["name"], *char.get("aliases", []), char.get("appearance", "")])
            self.captions[aid] = "\n".join([
                asset["description"], asset.get("image_prompt", ""), env["name"], *characters,
            ])
        self.bm25 = BM25(self.captions)
        self.vector = None
        if models.visual and self.paths:
            self.vector = VectorIndex(
                models.index_dir / "visual.npz", self.paths,
                [models.visual.url, models.visual.model, hashes],
            )
            if load_index:
                self.vector.load()

    def embed(self, contents):
        response = self.models.visual.post(input={"contents": contents})
        try:
            rows = sorted(response["output"]["embeddings"], key=lambda row: row["index"])
            if [row["index"] for row in rows] != list(range(len(contents))):
                raise ValueError("embedding indexes do not match inputs")
            return [row["embedding"] for row in rows]
        except (TypeError, KeyError, ValueError) as exc:
            raise ModelError("VISUAL_EMBED returned invalid embeddings") from exc

    def build_index(self):
        images = [{"image": data_uri(read_image(path.read_bytes()))} for path in self.paths.values()]
        vectors = []
        for start in range(0, len(images), 5):
            vectors.extend(self.embed(images[start:start + 5]))
        self.vector.build(vectors)
        return len(vectors)

    def text_matches(self, query, limit=10, use_dense=True):
        lexical = ranked(self.bm25.scores(query), limit)
        semantic = []
        if use_dense and self.vector and self.vector.index is not None:
            vector, = self.embed([{"text": query}])
            semantic = self.vector.search(vector, limit)
        return fuse([(1, semantic), (1, lexical)], limit)

    def image_matches(self, image, limit=10):
        feature = preview_features(image)
        distances = {aid: float(np.abs(feature - reference).mean())
                     for aid, reference in self.features.items()}
        # Color/layout proximity is only a fallback for near-duplicate references.
        near = ranked({aid: -distance for aid, distance in distances.items() if distance < 0.10}, limit)
        semantic = []
        if self.vector and self.vector.index is not None:
            vector, = self.embed([{"image": data_uri(image)}])
            semantic = self.vector.search(vector, limit)
        return fuse([(1, near), (1, semantic)], limit)

    def entities_from_image(self, image_hits, role):
        scores = {}
        for position, aid in enumerate(image_hits, 1):
            asset = self.corpus.assets[aid]
            candidates = (asset["character_ids"] if role == "characters"
                          else [asset["environment_id"]])
            preferred = "character_portrait" if role == "characters" else "background"
            for key in candidates:
                score = (1.5 if asset["asset_type"] == preferred else 1) / position
                scores[key] = max(scores.get(key, 0), score)
        return ranked(scores, 5)

    def presearch(self, image, story):
        if image is None:
            return {"ocr": "", "image_ids": [], "character_ids": [], "environment_ids": []}
        with ThreadPoolExecutor(max_workers=4) as pool:
            ocr = pool.submit(recognize, image)
            image_hits = pool.submit(self.image_matches, image)

            def candidates(role, entries):
                from_image = self.entities_from_image(image_hits.result(), role)
                from_ocr = story.entities(ocr.result(), entries)
                return fuse([(1, from_image), (2, from_ocr)], 5)

            characters = pool.submit(candidates, "characters", self.corpus.characters)
            environments = pool.submit(candidates, "environments", self.corpus.environments)
            return {"ocr": ocr.result(), "image_ids": image_hits.result(),
                    "character_ids": characters.result(), "environment_ids": environments.result()}
