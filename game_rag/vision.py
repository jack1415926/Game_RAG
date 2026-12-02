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
        self.prototypes = {}
        for cid, char in corpus.characters.items():
            if char.get("appearance"):
                self.prototypes[("characters", cid, "")] = f"{char['name']}：{char['appearance']}"
            for index, variant in enumerate(char.get("appearance_variants", [])):
                vid = variant.get("variant_id") or f"{index + 1}"
                self.prototypes[("characters", cid, vid)] = f"{char['name']}：{variant['description']}"
        for eid, env in corpus.environments.items():
            traits = "；".join([env.get("description", ""), *env.get("visual_traits", [])]).strip("；")
            if traits:
                self.prototypes[("environments", eid, "")] = f"{env['name']}：{traits}"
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
        if models.visual and (self.paths or self.prototypes):
            keys = [("assets", aid, "") for aid in self.paths] + list(self.prototypes)
            self.vector = VectorIndex(
                models.index_dir / "visual.npz", keys,
                [models.visual.url, models.visual.model, hashes, list(self.prototypes.values())],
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
        vectors = []
        paths = list(self.paths.values())
        for start in range(0, len(paths), 5):
            vectors.extend(self.embed([
                {"image": data_uri(read_image(path.read_bytes()))} for path in paths[start:start + 5]
            ]))
        descriptions = list(self.prototypes.values())
        for start in range(0, len(descriptions), 20):
            vectors.extend(self.embed([{"text": text} for text in descriptions[start:start + 20]]))
        self.vector.build(vectors)
        return len(vectors)

    def query_vectors(self, content, route, embedding_fallbacks):
        if not self.vector or self.vector.index is None:
            return []
        try:
            vector, = self.embed([content])
            return self.vector.search_with_scores(vector, len(self.vector.ids))
        except ModelError as exc:
            if embedding_fallbacks is not None:
                embedding_fallbacks[route] = str(exc)
            return []

    def text_matches(self, query, limit=10, use_dense=True, allowed_assets=None, *, embedding_fallbacks=None):
        def allowed(aid):
            return allowed_assets is None or aid in allowed_assets

        lexical = ranked({aid: score for aid, score in self.bm25.scores(query).items() if allowed(aid)}, limit)
        semantic = []
        if use_dense and self.paths:
            hits = self.query_vectors({"text": query}, "text_to_image", embedding_fallbacks)
            semantic = [key for (role, key, _), _score in hits
                        if role == "assets" and allowed(key)][:limit]
        return fuse([(1, semantic), (1, lexical)], limit)

    def image_signals(self, image, allowed_assets, embedding_fallbacks=None):
        feature = preview_features(image)
        distances = {}
        brightness = float(feature.mean())
        for aid, reference in self.features.items():
            if aid not in allowed_assets:
                continue
            raw = np.abs(feature - reference).mean()
            # Allow a modest exposure change while comparing the same spatial layout.
            gain = np.clip(reference.mean() / max(brightness, 0.01), 0.8, 1.25)
            corrected = np.abs(np.clip(feature * gain, 0, 1) - reference).mean()
            distances[aid] = float(min(raw, corrected))
        semantic = []
        if self.vector and self.vector.index is not None:
            semantic = self.query_vectors({"image": data_uri(image)}, "image_to_image", embedding_fallbacks)
        return distances, semantic

    def entity_matches(self, distances, semantic, role, image_hits):
        direct_type = "character_portrait" if role == "characters" else "background"
        local = ranked({aid: -distance for aid, distance in distances.items() if distance < 0.10
                        and self.corpus.assets[aid]["asset_type"] == direct_type}, 5)
        visual_refs = [aid for group, aid, _ in semantic if group == "assets" and aid in distances
                       and self.corpus.assets[aid]["asset_type"] == direct_type][:5]
        descriptions = [(eid, variant) for group, eid, variant in semantic if group == role][:5]

        def linked(asset_ids):
            ids = []
            for aid in asset_ids:
                asset = self.corpus.assets[aid]
                ids.extend(asset["character_ids"] if role == "characters" else [asset["environment_id"]])
            return ids

        return fuse([(2, linked(local)), (2, linked(visual_refs)),
                     (2, [eid for eid, _ in descriptions]), (1, linked(image_hits))], 5), descriptions

    def presearch(self, image, story, allowed_scenes=None, *, embedding_fallbacks=None):
        if image is None:
            return {"ocr": "", "image_ids": [], "close_image_ids": [],
                    "strong_image_scene": None,
                    "character_ids": [], "environment_ids": [], "appearances": [], "line_ids": []}, {}, []
        allowed_assets = {aid for aid in self.paths if allowed_scenes is None
                          or self.corpus.assets[aid]["scene_id"] in allowed_scenes}
        ocr_fallbacks = {}
        with ThreadPoolExecutor(max_workers=2) as pool:
            dialogue = pool.submit(self.dialogue_matches, image, story, allowed_scenes, ocr_fallbacks)
            distances, scored = self.image_signals(image, allowed_assets, embedding_fallbacks)
            semantic = [key for key, _ in scored]
            if allowed_scenes is not None:
                characters, environments = self.corpus.scene_entities(allowed_scenes)
                eligible = {
                    "assets": allowed_assets,
                    "characters": characters,
                    "environments": environments,
                }
                semantic = [key for key in semantic if key[1] in eligible[key[0]]]
            near = ranked({aid: -distance for aid, distance in distances.items() if distance < 0.10}, 10)
            close = [aid for aid in near if distances[aid] < 0.04]
            assets = [aid for role, aid, _ in semantic if role == "assets" and aid in allowed_assets][:10]
            image_hits = fuse([(1, near), (1, assets)], 10)
            characters = pool.submit(self.entity_matches, distances, semantic, "characters", image_hits)
            environment_ids, _ = self.entity_matches(distances, semantic, "environments", image_hits)
            character_ids, descriptions = characters.result()
            ocr, routes, line_ids, dense_support = dialogue.result()
        if embedding_fallbacks is not None:
            embedding_fallbacks.update(ocr_fallbacks)
        ocr_characters = story.entities(ocr, self.corpus.characters)
        ocr_environments = story.entities(ocr, self.corpus.environments)
        if allowed_scenes is not None:
            ocr_characters = [cid for cid in ocr_characters if cid in eligible["characters"]]
            ocr_environments = [eid for eid in ocr_environments if eid in eligible["environments"]]
        return {
            "ocr": ocr, "image_ids": image_hits, "close_image_ids": close,
            "strong_image_scene": self.corpus.assets[close[0]]["scene_id"] if close else None,
            "character_ids": fuse([(1, character_ids), (2, ocr_characters)], 5),
            "environment_ids": fuse([(1, environment_ids), (2, ocr_environments)], 5),
            "appearances": [
                {"character_id": cid, "variant_id": vid,
                 "description": self.prototypes[("characters", cid, vid)]}
                for cid, vid in descriptions if vid
            ],
            "line_ids": line_ids,
        }, routes, dense_support

    @staticmethod
    def dialogue_matches(image, story, allowed_scenes, embedding_fallbacks=None):
        ocr = recognize(image)[:1500]
        if not ocr:
            return "", {}, [], []
        return ocr, *story.ocr_routes(ocr, allowed_scenes, embedding_fallbacks)
