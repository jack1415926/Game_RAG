"""Combine four retrieval routes and recover complete Parent Sections."""
from .search import StorySearch, fuse
from .vision import Vision, data_uri, read_image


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
            "rerank": bool(self.models.rerank),
            "visual_rerank": bool(getattr(self.models, "visual_rerank", None)),
            "generation": bool(self.models.chat),
            "ocr": True, "reference_images": len(self.vision.paths),
        }

    def retrieve(self, query, image=None, limit=5, supplement=False, scope="all"):
        allowed_scenes = self.corpus.scene_ids(scope)
        participation = self.story.participation_targets(query) if image is None else []
        appearance = self.story.appearance_targets(query) if image is None and not participation else []
        if appearance and self.story.exact_lines(query):
            appearance = []
        target_characters = participation or appearance
        role_scenes = list(dict.fromkeys(
            sid for cid in target_characters for sid in self.story.character_scenes.get(cid, ())
            if allowed_scenes is None or sid in allowed_scenes
        ))
        if target_characters:
            allowed_scenes = set(role_scenes)
        clues, ocr_routes, dense_ocr = self.vision.presearch(image, self.story, allowed_scenes)
        ocr_text = clues["ocr"]
        text_routes, _, dense_text = self.story.text_search(query, allowed_scenes=allowed_scenes) if query else ({}, [], [])
        allowed_assets = None if allowed_scenes is None else {
            aid for aid, asset in self.corpus.assets.items() if asset["scene_id"] in allowed_scenes
        }
        image_text_ids = self.vision.text_matches(query, allowed_assets=allowed_assets) if query else []

        def scene_ids(asset_ids):
            return [self.corpus.assets[aid]["scene_id"] for aid in asset_ids]

        characters = clues["character_ids"]
        environments = clues["environment_ids"]
        linked_characters = list(dict.fromkeys(
            sid for cid in characters for sid, scene in self.corpus.scenes.items()
            if cid in scene["character_ids"] and (allowed_scenes is None or sid in allowed_scenes)
        ))
        linked_environments = list(dict.fromkeys(
            sid for eid in environments for sid, scene in self.corpus.scenes.items()
            if eid == scene["environment_id"] and (allowed_scenes is None or sid in allowed_scenes)
        ))
        routes = {
            "text_to_text": fuse(text_routes.values()),
            "text_to_image": scene_ids(image_text_ids),
            "image_to_image": scene_ids(clues["image_ids"]),
            "ocr_to_text": fuse(ocr_routes.values()),
        }
        combined = [*text_routes.values(), *ocr_routes.values(),
                    (0.6, routes["text_to_image"]), (1.5, routes["image_to_image"]),
                    (0.25, linked_characters), (0.35, linked_environments), (1, role_scenes)]
        ids = fuse(combined, 15)
        evidence_query = "\n".join(part for part in (query, ocr_text) if part)
        exact_query = set(text_routes.get("exact", (0, []))[1])
        exact_ocr = set(ocr_routes.get("exact", (0, []))[1])
        close_images = set(scene_ids(clues["close_image_ids"][:1]))
        confirmed = [signal for signal in (exact_query or set(dense_text), exact_ocr or set(dense_ocr), close_images)
                     if signal]
        conflict = len(confirmed) > 1 and not set.intersection(*confirmed)
        support = set(role_scenes).union(*confirmed)
        if ids:
            if (ids[0] in dense_text or ids[0] in dense_ocr or self.story.supports_text(query, ids[0])):
                support.add(ids[0])
            if (self.capabilities()["visual_vector"] and routes["image_to_image"]
                    and ids[0] == routes["image_to_image"][0] and ids[0] in linked_environments):
                support.add(ids[0])

        retry_needed = supplement and (not ids or ids[0] not in support or conflict)
        fuzzy_lines = []
        if retry_needed:
            retry, fuzzy_lines = self.story.supplement(query, ocr_text, allowed_scenes)
            shared_entities = [sid for sid in linked_environments if sid in linked_characters]
            routes["supplement"] = fuse([(2, retry), (1, shared_entities)], 10)
            ids = fuse([*combined, (2, routes["supplement"])], 15)
            fuzzy_scenes = {self.corpus.lines[lid][0] for lid in fuzzy_lines}
            if not support and len(fuzzy_scenes) == 1:
                support.update(fuzzy_scenes)
        ocr_usable = exact_ocr or dense_ocr or (ids and self.story.supports_text(ocr_text, ids[0]))
        rerank_query = evidence_query if query or ocr_usable else ""
        ids, ranking = self.rank_candidates(rerank_query, image, ids, clues["image_ids"])
        exact = exact_query & exact_ocr if exact_query and exact_ocr else exact_query or exact_ocr
        if len(exact) == 1 and not conflict:
            pinned, = exact
            ids = [pinned, *(sid for sid in ids if sid != pinned)]
        status = ("conflicting" if conflict else "empty" if not ids else
                  "supported" if ids[0] in support else "weak")
        ids = ids[:limit]
        citations = self.story.citations(
            evidence_query, ids, ocr_text.splitlines(), fuzzy_lines, target_characters
        )
        images = fuse([(1, image_text_ids), (2, clues["image_ids"])], limit)
        character_ids = list(dict.fromkeys([
            *target_characters, *characters, *self.story.entities(query, self.corpus.characters),
        ]))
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
                "target_character_ids": target_characters,
            },
            "participation_query": bool(participation),
            "routes": routes,
            "ranking": ranking,
            "evidence": {"status": status, "retried": retry_needed},
            "scope": scope,
            "capabilities": self.capabilities(),
        }

    def rank_candidates(self, query, image, ids, image_ids):
        if len(ids) < 2:
            return ids, "rrf"
        if query and self.models.rerank:
            return self.story.rerank(query, ids), "text_rerank"
        visual = getattr(self.models, "visual_rerank", None)
        if image is not None and visual:
            documents = []
            references = {}
            for aid in image_ids[:4]:
                references.setdefault(self.corpus.assets[aid]["scene_id"], self.vision.paths[aid])
            for sid in ids:
                if sid in references:
                    documents.append({"image": data_uri(read_image(references[sid].read_bytes()))})
                else:
                    documents.append({"text": self.story.scene_text[sid][:3500]})
            indexes = visual.rank_image(data_uri(image), documents)
            return [ids[index] for index in indexes], "visual_rerank"
        if image is not None and not query and image_ids:
            direct = [self.corpus.assets[aid]["scene_id"] for aid in image_ids
                      if self.corpus.assets[aid]["scene_id"] in ids]
            return fuse([(1, ids), (2, direct)], len(ids)), "local_image_rerank"
        return ids, "rrf"
