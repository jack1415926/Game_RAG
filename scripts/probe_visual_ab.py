"""Compare the local screenshot baseline with a CLIP image-only index."""
import argparse
from base64 import b64decode
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import onnxruntime as ort
from PIL import Image

from game_rag.corpus import Corpus, ROOT, read_json
from game_rag.models import VectorIndex
from game_rag.retrieval import Retriever
from game_rag.service import AgentLoop
from game_rag.vision import data_uri, read_image, recognize


def clip_pixels(image):
    scale = 224 / min(image.size)
    resized = image.resize(tuple(int(dimension * scale) for dimension in image.size), Image.Resampling.BICUBIC)
    left = round((resized.width - 224) / 2)
    top = round((resized.height - 224) / 2)
    cropped = resized.crop((left, top, left + 224, top + 224))
    pixels = np.asarray(cropped, dtype=np.float32) / 255
    mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
    return np.moveaxis((pixels - mean) / std, -1, 0)


def clip_embedder(weights):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(weights), sess_options=options, providers=["CPUExecutionProvider"])

    def embed(contents):
        vectors = []
        for content in contents:
            image = read_image(b64decode(content["image"].split(",", 1)[1]))
            pixels = clip_pixels(image)[None, ...]
            vector, = session.run(["image_embeds"], {"pixel_values": pixels})
            vectors.append(vector[0].tolist())
        return vectors

    return embed


def run_cases(engine, cases, raw_hits):
    agent = AgentLoop(engine)
    rows = []
    for case, image in cases:
        raw_hits.clear()
        start = perf_counter()
        result = agent.answer("", image, scope=case["scope"])
        elapsed = (perf_counter() - start) * 1000
        sections = [scene["section_id"] for scene in result["sections"]]
        assets = [asset["asset_id"] for asset in result["images"]]
        expected_scene = next(iter(case.get("sections", [])), None)
        expected_asset = next(iter(case.get("images", [])), None)
        passed = (
            sections[:1] == [expected_scene] and assets[:1] == [expected_asset]
            and result["answer_section_ids"] == [expected_scene]
            if expected_scene else result["mode"] == "insufficient"
        )
        row = {
            "id": case["id"], "expected_scene": expected_scene, "expected_asset": expected_asset,
            "scene_top1": next(iter(sections), None), "asset_top1": next(iter(assets), None),
            "scene_rank": sections.index(expected_scene) + 1 if expected_scene in sections else None,
            "asset_rank": assets.index(expected_asset) + 1 if expected_asset in assets else None,
            "answer_sections": result["answer_section_ids"], "evidence": result["evidence"]["status"],
            "ocr": result["clues"]["ocr"], "latency_ms": round(elapsed, 2), "pass": passed,
        }
        if raw_hits:
            scene_scores = {}
            for (_, asset_id, _), score in raw_hits:
                scene_id = engine.corpus.assets[asset_id]["scene_id"]
                scene_scores.setdefault(scene_id, score)
            best = list(scene_scores.values())
            row["vector_asset_top1"] = raw_hits[0][0][1]
            row["vector_top1_score"] = round(best[0], 4)
            row["vector_scene_margin"] = round(best[0] - best[1], 6) if len(best) > 1 else None
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    images = args.images or (args.source if args.source.is_dir() else args.source.parent) / "images"
    models = SimpleNamespace(text=None, visual=None, rerank=None, chat=None)
    engine = Retriever(Corpus(args.source), models, images, load_index=False)

    cases = []
    eval_dir = ROOT / "data/eval"
    for filename in ("fogtide_expanded_images.json", "fogtide_visual_negatives.json"):
        for case in read_json(eval_dir / filename):
            cases.append((case, read_image((eval_dir / case["image"]).read_bytes())))
    recognize(cases[0][1])  # Keep OCR initialization outside the two timed runs.
    raw_hits = []
    baseline = run_cases(engine, cases, raw_hits)

    embed = clip_embedder(args.weights)
    asset_ids = list(engine.vision.paths)
    with TemporaryDirectory() as directory:
        index = VectorIndex(Path(directory) / "clip.npz",
                            [("assets", aid, "") for aid in asset_ids], args.weights.name)
        index.build(embed([
            {"image": data_uri(read_image(engine.vision.paths[aid].read_bytes()))} for aid in asset_ids
        ]))
        engine.vision.vector = index
        search = index.search_with_scores

        def record_hits(vector, limit):
            hits = search(vector, limit)
            raw_hits[:] = hits
            return hits

        with patch.object(engine.vision, "embed", embed), patch.object(index, "search_with_scores", record_hits):
            clip = run_cases(engine, cases, raw_hits)
        print(json.dumps({"reference_images": len(asset_ids), "embedding_dimensions": index.index.d,
                          "local": baseline, "clip": clip}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
