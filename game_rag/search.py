"""Scene-level retrieval with child chunks, profiles, RRF and parent recovery."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from math import log1p
import re
import unicodedata

from .corpus import make_chunks, token_counter
from .models import VectorIndex


QUESTION_WORDS = re.compile(
    r"为什么|为何|怎么会|如何|是谁|谁|什么原因|多少|哪一天|什么时候|在哪里|是否|会不会|能不能|吗"
)


def normalize(text):
    return unicodedata.normalize("NFKC", text).casefold()


def compact(text):
    return "".join(char for char in normalize(text) if char.isalnum())


def terms(text):
    for run in re.findall(r"[\u3400-\u9fff]+|[^\W_\u3400-\u9fff]+", normalize(text)):
        if "\u3400" <= run[0] <= "\u9fff":
            yield from (run[i:i + 2] for i in range(len(run) - 1))
        else:
            yield run


class BM25:
    def __init__(self, documents):
        self.documents = {key: Counter(terms(text)) for key, text in documents.items()}
        self.lengths = {key: sum(counts.values()) for key, counts in self.documents.items()}
        self.average = sum(self.lengths.values()) / max(1, len(documents)) or 1
        frequency = Counter(term for counts in self.documents.values() for term in counts)
        self.idf = {term: log1p((len(documents) - df + 0.5) / (df + 0.5))
                    for term, df in frequency.items()}

    def scores(self, query):
        query = set(terms(query))
        scores = {}
        for key, counts in self.documents.items():
            scale = 1.2 * (0.25 + 0.75 * self.lengths[key] / self.average)
            score = sum(self.idf[term] * counts[term] * 2.2 / (counts[term] + scale)
                        for term in sorted(query & counts.keys()))
            if score:
                scores[key] = score
        return scores


def ranked(scores, limit=30):
    return sorted(scores, key=lambda key: (-scores[key], key))[:limit]


def fuse(routes, limit=30):
    scores = defaultdict(float)
    for weight, ids in routes:
        for position, key in enumerate(dict.fromkeys(ids), 1):
            scores[key] += weight / (60 + position)
    return ranked(scores, limit)


@dataclass(frozen=True)
class Document:
    text: str
    scenes: tuple[str, ...]


class StorySearch:
    def __init__(self, corpus, models, tokenizer=None, load_index=True):
        self.corpus, self.models = corpus, models
        self.tokenizer = tokenizer or token_counter()
        self.chunks = make_chunks(corpus, self.tokenizer)
        self.chunk_lines = {c["chunk_id"]: c["original_line_ids"] for c in self.chunks}
        self.documents = {
            c["chunk_id"]: Document(c["index_text"], (c["parent_scene_id"],)) for c in self.chunks
        }
        self.character_scenes = {}
        self.appearance_terms = {}
        for cid, profile in corpus.characters.items():
            scenes = tuple(sid for sid, scene in corpus.scenes.items() if cid in scene["character_ids"])
            if scenes:
                self.character_scenes[cid] = scenes
                appearance = [profile.get("appearance", ""),
                              *(variant["description"] for variant in profile.get("appearance_variants", []))]
                self.appearance_terms[cid] = set(terms("\n".join(appearance)))
                description = [profile["name"], *profile.get("aliases", []), profile.get("appearance", ""),
                               profile.get("background", ""), profile.get("personality", "")]
                description.extend(v["description"] for v in profile.get("appearance_variants", []))
                self.documents[f"character:{cid}"] = Document("\n".join(description), scenes)
        for eid, env in corpus.environments.items():
            scenes = tuple(sid for sid, scene in corpus.scenes.items() if eid == scene["environment_id"])
            if scenes:
                description = [env["name"], *env.get("aliases", []), env.get("description", ""),
                               *env.get("visual_traits", [])]
                self.documents[f"environment:{eid}"] = Document("\n".join(description), scenes)
        self.bm25 = BM25({key: doc.text for key, doc in self.documents.items()})
        self.line_text = {lid: compact(line["text"]) for lid, (_, line) in corpus.lines.items()}
        self.line_bm25 = BM25({lid: f"{corpus.speaker(line)} {line['text']}"
                              for lid, (_, line) in corpus.lines.items()})
        self.scene_text = {
            sid: "\n".join([scene["title"], scene.get("summary", ""),
                             *(f"{corpus.speaker(line)}：{line['text']}" for line in scene["dialogues"])])
            for sid, scene in corpus.scenes.items()
        }
        self.scene_terms = {sid: set(terms(text)) for sid, text in self.scene_text.items()}
        self.scene_context_terms = {sid: set(words) for sid, words in self.scene_terms.items()}
        for key, doc in self.documents.items():
            if key not in self.chunk_lines:
                profile_terms = set(terms(doc.text))
                for sid in doc.scenes:
                    self.scene_context_terms[sid].update(profile_terms)
        self.vector = None
        if models.text:
            self.vector = VectorIndex(
                models.index_dir / "text.npz", self.documents,
                [models.text.url, models.text.model, [doc.text for doc in self.documents.values()]],
            )
            if load_index:
                self.vector.load()

    def build_index(self):
        texts = [doc.text for doc in self.documents.values()]
        vectors = []
        for start in range(0, len(texts), 10):
            vectors.extend(self.models.text.embed(texts[start:start + 10]))
        self.vector.build(vectors)
        return len(vectors)

    def exact_lines(self, query):
        query = compact(query)
        if len(query) < 4:
            return []
        return [lid for lid, text in self.line_text.items()
                if query in text or (len(text) >= 8 and text in query)]

    def entities(self, query, entries):
        text = compact(query)
        return [key for key, entry in entries.items()
                if any(compact(name) and compact(name) in text
                       for name in (entry["name"], *entry.get("aliases", [])))]

    def participation_targets(self, query):
        characters = self.entities(query, self.corpus.characters)
        if not characters:
            return []
        names = sorted({compact(name) for cid in characters
                        for name in (self.corpus.characters[cid]["name"],
                                     *self.corpus.characters[cid].get("aliases", []))}, key=len, reverse=True)
        pattern = "|".join(map(re.escape, filter(None, names)))
        question = re.sub(pattern, "", compact(query)).strip("和与及跟")
        if re.fullmatch(
            r"(?:请问|想知道)?(?:和|与|及|跟)*(?:曾经|曾|之前|此前)?"
            r"(?:(?:参与|参加|出现|登场|出场|经历)(?:过|了|在)?(?:哪些|什么)(?:场景|剧情|事件)"
            r"|有(?:过)?(?:哪些|什么)(?:剧情|经历)"
            r"|在(?:哪些|什么)(?:场景|剧情|事件)(?:里|中)?(?:参与|出现|登场|出场)(?:过|了)?)",
            question,
        ):
            return characters
        return []

    def appearance_targets(self, query):
        description = re.sub(
            r"(?:的(?:角色|人物|人))?(?:之前|曾经|曾)?(?:说过|说了|有)(?:哪些|什么)(?:台词|对白|对话)$",
            "", normalize(query).strip(" ？?。"),
        )
        query_terms = set(terms(description))
        if len(query_terms) < 3:
            return []
        matches = {cid: len(query_terms & profile_terms) for cid, profile_terms in self.appearance_terms.items()}
        order = ranked(matches, 2)
        if not order:
            return []
        best = matches[order[0]]
        second = matches[order[1]] if len(order) > 1 else 0
        if best / len(query_terms) >= 0.55 and best - second >= 2:
            return order[:1]
        return []

    def _scenes(self, ids, allowed_scenes):
        return list(dict.fromkeys(sid for doc_id in ids for sid in self.documents[doc_id].scenes
                                  if allowed_scenes is None or sid in allowed_scenes))[:30]

    def routes(self, query, use_dense=True, allowed_scenes=None):
        return self.text_search(query, use_dense, allowed_scenes)[0]

    def text_search(self, query, use_dense=True, allowed_scenes=None):
        identifier = query.strip()
        if identifier in self.corpus.lines:
            identifier = self.corpus.lines[identifier][0]
        if identifier in self.corpus.scenes:
            eligible = allowed_scenes is None or identifier in allowed_scenes
            return ({"identifier": (4, [identifier])} if eligible else {}), [], []
        if allowed_scenes is not None and not allowed_scenes:
            return {}, [], []
        exact = self.exact_lines(query)
        scores = self.bm25.scores(query)
        if allowed_scenes is not None:
            scores = {key: score for key, score in scores.items()
                      if any(sid in allowed_scenes for sid in self.documents[key].scenes)}
        routes = {
            "exact": (3, [self.corpus.lines[lid][0] for lid in exact if allowed_scenes is None
                          or self.corpus.lines[lid][0] in allowed_scenes]),
            "bm25": (1, self._scenes(ranked(scores), allowed_scenes)),
        }
        dense_ids = []
        dense_support = []
        if use_dense and self.vector and self.vector.index is not None:
            vector, = self.models.text.embed([query])
            limit = 30 if allowed_scenes is None else len(self.vector.ids)
            scene_scores = {}
            for key, score in self.vector.search_with_scores(vector, limit):
                scenes = [sid for sid in self.documents[key].scenes if allowed_scenes is None or sid in allowed_scenes]
                if scenes:
                    dense_ids.append(key)
                    for sid in scenes:
                        scene_scores.setdefault(sid, score)
                    if len(dense_ids) == 30:
                        break
            routes["text_vector"] = (1, self._scenes(dense_ids, allowed_scenes))
            order = ranked(scene_scores, 2)
            if order and scene_scores[order[0]] >= 0.8 and (
                len(order) == 1 or scene_scores[order[0]] - scene_scores[order[1]] >= 0.06
            ):
                dense_support = order[:1]
        return routes, dense_ids, dense_support

    def ocr_routes(self, text, allowed_scenes):
        routes, dense_ids, dense_support = self.text_search(text, allowed_scenes=allowed_scenes)
        exact = list(dict.fromkeys(lid for phrase in (text, *text.splitlines())
                                   for lid in self.exact_lines(phrase)
                                   if allowed_scenes is None or self.corpus.lines[lid][0] in allowed_scenes))
        scores = {lid: score for lid, score in self.line_bm25.scores(text).items()
                  if allowed_scenes is None or self.corpus.lines[lid][0] in allowed_scenes}
        dense_lines = [lid for key in dense_ids for lid in self.chunk_lines.get(key, ())]
        line_ids = list(dict.fromkeys(exact + fuse([(2, ranked(scores, 8)), (1, dense_lines)], 8)))[:8]
        if exact:
            routes["exact"] = (3, [self.corpus.lines[lid][0] for lid in exact])
        if line_ids:
            routes["ocr_dialogue"] = (0.75, [self.corpus.lines[lid][0] for lid in line_ids])
        return routes, line_ids, dense_support

    def supports_text(self, query, scene_id, allow_context=True):
        query_terms = set(terms(query))
        scene = self.corpus.scenes[scene_id]
        if query and compact(query) in {compact(scene["title"]), compact(scene["section_id"])}:
            return True
        if 1 <= len(query_terms) <= 2 and set(self.entities(query, self.corpus.characters)).intersection(
            scene["character_ids"]
        ):
            return True
        if QUESTION_WORDS.search(query):
            return self.supports_question(query, self.scene_terms[scene_id])
        evidence_terms = self.scene_context_terms[scene_id] if allow_context else self.scene_terms[scene_id]
        shared = len(query_terms & evidence_terms)
        return shared >= 2 and shared / len(query_terms) >= 0.40

    def supports_question(self, query, evidence_terms):
        parts = QUESTION_WORDS.split(normalize(query))
        names = [
            normalize(name) for key in self.entities(query, self.corpus.characters)
            for name in (self.corpus.characters[key]["name"], *self.corpus.characters[key].get("aliases", []))
            if name
        ]
        subjects = re.compile("|".join(map(re.escape, sorted(names, key=len, reverse=True)))) if names else None
        if subjects:
            parts = [subjects.sub(" ", part) for part in parts]
        claims = [set(terms(part)) for part in parts if compact(part) not in {"", "的", "是", "在"}]
        return bool(claims) and all(
            len(words & evidence_terms) >= max(1, len(words) * 0.55) for words in claims
        )

    def supplement(self, query, ocr, allowed_scenes):
        phrases = list(dict.fromkeys(
            fragment.strip() for fragment in re.split(r"[\n，。！？、；,.!?;]", "\n".join((query, ocr)))
            if fragment.strip()
        ))[:5]
        retry, fuzzy = [], {}
        for phrase in phrases:
            joined = re.sub(r"\s+", "", phrase)
            retry.append((1, fuse(self.routes(joined, False, allowed_scenes).values(), 8)))
            needle = compact(joined)
            if not 6 <= len(needle) <= 80:
                continue
            line_scores = {lid: score for lid, score in self.line_bm25.scores(joined).items()
                           if allowed_scenes is None or self.corpus.lines[lid][0] in allowed_scenes}
            for lid in ranked(line_scores, 30):
                blocks = SequenceMatcher(None, needle, self.line_text[lid], autojunk=False).get_matching_blocks()[:-1]
                if not blocks:
                    continue
                locality = blocks[-1].b + blocks[-1].size - blocks[0].b
                coverage = sum(block.size for block in blocks) / len(needle)
                if (max(block.size for block in blocks) >= 4 and coverage >= 0.78
                        and locality <= len(needle) * 1.5):
                    fuzzy[lid] = max(fuzzy.get(lid, 0), coverage)
        fuzzy_lines = ranked(fuzzy, 5)
        retry.append((3, [self.corpus.lines[lid][0] for lid in fuzzy_lines]))
        return fuse(retry, 10), fuzzy_lines

    def rerank(self, query, scene_ids):
        if self.models.rerank and query and len(scene_ids) > 1:
            indexes = self.models.rerank.rank(query, [self.scene_text[sid][:3500] for sid in scene_ids])
            return [scene_ids[index] for index in indexes]
        return scene_ids

    def citations(self, query, scene_ids, phrases=(), preferred_lines=(), target_characters=()):
        exact = {lid for phrase in (query, *phrases) for lid in self.exact_lines(phrase)}
        exact.update(phrase.strip() for phrase in phrases if phrase.strip() in self.corpus.lines)
        preferred = set(preferred_lines)
        scores = self.line_bm25.scores(query)
        result = []
        for sid in scene_ids:
            lines = self.corpus.scenes[sid]["dialogues"]
            if target_characters:
                lines = [line for line in lines if line["speaker_id"] in target_characters
                         or line["line_id"] in exact or line["line_id"] in preferred]
            selected = sorted(lines, key=lambda line: (
                line["line_id"] not in exact, line["line_id"] not in preferred,
                -scores.get(line["line_id"], 0), line["sequence_no"],
            ))[:2]
            result.extend(self.citation(sid, line) for line in selected)
        return result

    def citation(self, sid, line):
        return {"section_id": sid, "line_id": line["line_id"], "speaker": self.corpus.speaker(line),
                "type": line["line_type"], "text": line["text"]}
