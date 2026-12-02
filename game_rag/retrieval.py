"""Combine four retrieval routes and recover complete Parent Sections."""
from .search import StorySearch, fuse
from .vision import Vision


class Retriever:
    def __init__(self, corpus, models, images, tokenizer=None, load_index=True):
        self.corpus = corpus
        self.story = StorySearch(corpus, models, tokenizer, load_index)
        self.vision = Vision(corpus, models, images, load_index)
        self.models = models

    def capabilities(self):
        return {
            "text_vector": bool(self.story.vector and self.story.vector.index is not None),
            "visual_vector": bool(self.vision.vector and self.vision.vector.index is not None),
            "rerank": bool(self.models.rerank), "generation": bool(self.models.chat),
            "ocr": True, "reference_images": len(self.vision.paths),
        }

    def retrieve(self, query, image=None, limit=5, supplement=False):
        clues = self.vision.presearch(image, self.story)
        ocr_text = clues["ocr"][:1500]
        text_routes = self.story.routes(query) if query else {}
        image_text_ids = self.vision.text_matches(query) if query else []
        ocr_routes = self.story.routes(ocr_text) if ocr_text else {}
        ocr_exact = ocr_routes.get("exact", (0, []))[1]
        for line in ocr_text.splitlines():
            ocr_exact += [self.corpus.lines[lid][0] for lid in self.story.exact_lines(line)]
        if ocr_exact:
            ocr_routes["exact"] = (3, ocr_exact)

        def scene_ids(asset_ids):
            return [self.corpus.assets[aid]["scene_id"] for aid in asset_ids]

        characters = clues["character_ids"]
        environments = clues["environment_ids"]
        linked_characters = list(dict.fromkeys(
            sid for cid in characters for sid, scene in self.corpus.scenes.items()
            if cid in scene["character_ids"]
        ))
        linked_environments = list(dict.fromkeys(
            sid for eid in environments for sid, scene in self.corpus.scenes.items()
            if eid == scene["environment_id"]
        ))
        routes = {
            "text_to_text": fuse(text_routes.values()),
            "text_to_image": scene_ids(image_text_ids),
            "image_to_image": scene_ids(clues["image_ids"]),
            "ocr_to_text": fuse(ocr_routes.values()),
        }
        combined = [*text_routes.values(), *ocr_routes.values(),
                    (0.6, routes["text_to_image"]), (1.5, routes["image_to_image"]),
                    (0.25, linked_characters), (0.35, linked_environments)]
        ids = fuse(combined, 15)
        evidence_query = "\n".join(part for part in (query, ocr_text) if part)
        if supplement and not ids and image is None and query:
            # One local retry for input such as “某一段 / 引号内容” or tokenized/OCR-like text.
            expanded = query.replace(" ", "").replace("　", "")
            if expanded != query:
                retry = self.story.routes(expanded, use_dense=False)
                ids = fuse(retry.values(), 15)
                routes["supplement"] = ids
                evidence_query = expanded
        ids = self.story.rerank(evidence_query, ids)[:limit]
        citations = self.story.citations(evidence_query, ids, ocr_text.splitlines())
        images = fuse([(1, image_text_ids), (2, clues["image_ids"])], limit)
        character_ids = list(dict.fromkeys([*characters, *self.story.entities(query, self.corpus.characters)]))
        environment_ids = list(dict.fromkeys([
            *environments, *self.story.entities(query, self.corpus.environments),
        ]))
        visible_characters = set(character_ids)
        for sid in ids:
            visible_characters.update(self.corpus.scenes[sid]["character_ids"])
            visible_characters.update(line["speaker_id"] for line in self.corpus.scenes[sid]["dialogues"]
                                      if line["line_type"] == "dialogue")
        return {
            "sections": [self.corpus.scenes[sid] for sid in ids],
            "character_names": {
                cid: char["name"] for cid, char in self.corpus.characters.items()
                if cid in visible_characters
            },
            "environment_names": {eid: self.corpus.environments[eid]["name"] for eid in environment_ids},
            "citations": citations,
            "images": [self.corpus.assets[aid] for aid in images],
            "clues": {
                **clues,
                "character_ids": character_ids, "environment_ids": environment_ids,
            },
            "routes": routes,
            "capabilities": self.capabilities(),
        }
