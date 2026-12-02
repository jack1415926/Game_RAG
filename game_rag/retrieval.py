"""Combine four retrieval routes and recover complete Parent Sections."""
import re

from .models import ModelError
from .search import MIN_QUOTE_CHARS, QUESTION_WORDS, StorySearch, compact, fuse
from .vision import Vision, data_uri, read_image


SCREENSHOT_LOOKUP = re.compile(
    r"(?:请问)?(?:这|(?:这张)?(?:图|截图|画面)(?:里|中)?)(?:的|是)?"
    r"(?:在哪(?:里|儿)|哪(?:里|个场景|段剧情|一关)|什么(?:场景|地方)|谁(?:的立绘)?)[？?。]?"
)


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
        identifier = query.strip()
        is_identifier = identifier in self.corpus.scenes or identifier in self.corpus.lines
        question, allowed_scenes, context_scenes, phase = self.story.question_context(query, allowed_scenes)
        participation = self.story.participation_targets(query) if image is None and not is_identifier else []
        appearance = self.story.appearance_targets(query) if image is None and not participation and not is_identifier else []
        if appearance and self.story.exact_lines(query):
            appearance = []
        target_characters = participation or appearance
        role_scenes = list(dict.fromkeys(
            sid for cid in target_characters for sid in self.story.character_scenes.get(cid, ())
            if allowed_scenes is None or sid in allowed_scenes
        ))
        if target_characters:
            allowed_scenes = set(role_scenes)
        embedding_fallbacks = {}
        clues, ocr_routes, dense_ocr = self.vision.presearch(
            image, self.story, allowed_scenes, embedding_fallbacks=embedding_fallbacks
        )
        ocr_text = clues["ocr"]
        text_routes, _, dense_text = (
            self.story.text_search(question, allowed_scenes=allowed_scenes, embedding_fallbacks=embedding_fallbacks)
            if query else ({}, [], [])
        )
        allowed_assets = None if allowed_scenes is None else {
            aid for aid, asset in self.corpus.assets.items() if asset["scene_id"] in allowed_scenes
        }
        image_text_ids = (
            self.vision.text_matches(query, allowed_assets=allowed_assets, embedding_fallbacks=embedding_fallbacks)
            if query and not is_identifier else []
        )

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
        exact_query = set(text_routes.get("identifier", text_routes.get("exact", (0, [])))[1])
        exact_ocr = set(ocr_routes.get("exact", (0, []))[1])
        has_ocr_phrase = len(compact(ocr_text)) >= MIN_QUOTE_CHARS
        unique_exact_ocr = exact_ocr if len(exact_ocr) == 1 else set()
        ocr_support = set(dense_ocr) if not exact_ocr and has_ocr_phrase else unique_exact_ocr
        strong_scene = clues["strong_image_scene"]
        strong_images = {strong_scene} if strong_scene else set()
        confirmed = [signal for signal in (exact_query or set(dense_text), ocr_support, strong_images)
                     if signal]
        conflict = len(confirmed) > 1 and not set.intersection(*confirmed)
        visual_lookup = not query or bool(SCREENSHOT_LOOKUP.fullmatch(query))
        support = set(role_scenes).union(exact_query, dense_text)
        if visual_lookup and image is not None:
            support.update(ocr_support, strong_images)
        support.update(sid for sid in ids if self.story.supports_text(question, sid))

        retry_needed = supplement and (not ids or ids[0] not in support or conflict)
        fuzzy_lines = []
        if retry_needed:
            retry, fuzzy_lines = self.story.supplement(question, ocr_text, allowed_scenes)
            shared_entities = [sid for sid in linked_environments if sid in linked_characters]
            routes["supplement"] = fuse([(2, retry), (1, shared_entities)], 10)
            ids = fuse([*combined, (2, routes["supplement"])], 15)
            fuzzy_scenes = {self.corpus.lines[lid][0] for lid in fuzzy_lines}
            ocr_can_supplement = visual_lookup and has_ocr_phrase and not exact_ocr
            if not support and len(fuzzy_scenes) == 1 and (
                ocr_can_supplement or (not visual_lookup and not QUESTION_WORDS.search(query))
            ):
                support.update(fuzzy_scenes)
            if ocr_can_supplement and not support and routes["ocr_to_text"]:
                best_ocr = routes["ocr_to_text"][0]
                if self.story.supports_text(ocr_text, best_ocr, allow_context=False):
                    support.add(best_ocr)
            if image is None and not (phase or exact_query or dense_text or target_characters):
                causal = self.story.causal_evidence(question, allowed_scenes)
                if causal:
                    sid, lid = causal
                    support = {sid}
                    fuzzy_lines = [lid]
                    routes["causal"] = [sid]
                    ids = [sid, *(candidate for candidate in ids if candidate != sid)][:15]
        details = (
            self.story.temporal_passages(question, phase, ids, context_scenes)
            if phase else self.story.requested_details(question, ids)
        )
        excerpts = None
        if phase:
            excerpts = {lid: sentences for scene in details.values() for lid, sentences in scene.items()}
        if details is not None:
            support = set(details)
            fuzzy_lines = [line for lines in details.values() for line in lines]
        ocr_usable = ocr_support or (has_ocr_phrase and ids and self.story.supports_text(ocr_text, ids[0]))
        rerank_query = evidence_query if query or ocr_usable else ""
        ids, ranking = self.rank_candidates(rerank_query, image, ids, clues["image_ids"])
        exact = (
            exact_query & unique_exact_ocr
            if exact_query and unique_exact_ocr else exact_query or unique_exact_ocr
        )
        if len(exact) == 1 and not conflict:
            pinned, = exact
            ids = [pinned, *(sid for sid in ids if sid != pinned)]
        if not conflict:
            ids.sort(key=lambda sid: (sid not in support, bool(context_scenes and sid not in context_scenes)))
        status = ("conflicting" if conflict else "empty" if not ids else
                  "supported" if ids[0] in support else "weak")
        ids = ids[:limit]
        citations = self.story.citations(
            "\n".join(part for part in (question, ocr_text) if part),
            ids, [query, *ocr_text.splitlines()], fuzzy_lines, target_characters, excerpts=excerpts
        )
        images = fuse([(1, image_text_ids), (2, clues["image_ids"])], limit)
        character_ids = list(dict.fromkeys([
            *target_characters, *characters, *self.story.entities(query, self.corpus.characters),
        ]))
        environment_ids = list(dict.fromkeys([
            *environments, *self.story.entities(query, self.corpus.environments),
        ]))
        if allowed_scenes is not None:
            eligible_characters, eligible_environments = self.corpus.scene_entities(allowed_scenes)
            character_ids = [cid for cid in character_ids if cid in eligible_characters]
            environment_ids = [eid for eid in environment_ids if eid in eligible_environments]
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
            "participation_total": len(role_scenes) if participation else None,
            "supported_section_ids": [sid for sid in ids if sid in support and not conflict],
            "routes": routes,
            "embedding_fallbacks": embedding_fallbacks,
            "ranking": ranking,
            "evidence": {"status": status, "retried": retry_needed, **({"phase": phase} if phase else {})},
            "scope": scope,
            "capabilities": self.capabilities(),
        }

    def rank_candidates(self, query, image, ids, image_ids):
        if len(ids) < 2:
            return ids, "rrf"
        if query and self.models.rerank:
            try:
                return self.story.rerank(query, ids), "text_rerank"
            except ModelError:
                return ids, "text_rerank_fallback"
        visual = getattr(self.models, "visual_rerank", None)
        ranking = "rrf"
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
            try:
                indexes = visual.rank_image(data_uri(image), documents)
                return [ids[index] for index in indexes], "visual_rerank"
            except ModelError:
                ranking = "visual_rerank_fallback"
        if image is not None and not query and image_ids:
            direct = [self.corpus.assets[aid]["scene_id"] for aid in image_ids
                      if self.corpus.assets[aid]["scene_id"] in ids]
            ids = fuse([(1, ids), (2, direct)], len(ids))
            if ranking == "rrf":
                ranking = "local_image_rerank"
        return ids, ranking
