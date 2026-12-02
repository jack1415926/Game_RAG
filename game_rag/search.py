"""Scene-level retrieval with child chunks, profiles, RRF and parent recovery."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import log1p
import re
import unicodedata

from .corpus import make_chunks, token_counter
from .models import VectorIndex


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
        self.documents = {
            c["chunk_id"]: Document(c["index_text"], (c["parent_scene_id"],)) for c in self.chunks
        }
        for cid, profile in corpus.characters.items():
            scenes = tuple(sid for sid, scene in corpus.scenes.items() if cid in scene["character_ids"])
            if scenes:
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

    def _scenes(self, ids):
        return list(dict.fromkeys(sid for doc_id in ids for sid in self.documents[doc_id].scenes))

    def routes(self, query, use_dense=True):
        exact = self.exact_lines(query)
        routes = {
            "exact": (3, [self.corpus.lines[lid][0] for lid in exact]),
            "bm25": (1, self._scenes(ranked(self.bm25.scores(query)))),
        }
        if use_dense and self.vector and self.vector.index is not None:
            vector, = self.models.text.embed([query])
            routes["text_vector"] = (1, self._scenes(self.vector.search(vector, 30)))
        return routes

    def rerank(self, query, scene_ids):
        if self.models.rerank and query and len(scene_ids) > 1:
            indexes = self.models.rerank.rank(query, [self.scene_text[sid][:3500] for sid in scene_ids])
            return [scene_ids[index] for index in indexes]
        return scene_ids

    def citations(self, query, scene_ids, phrases=()):
        exact = {lid for phrase in (query, *phrases) for lid in self.exact_lines(phrase)}
        scores = self.line_bm25.scores(query)
        result = []
        for sid in scene_ids:
            lines = self.corpus.scenes[sid]["dialogues"]
            selected = sorted(lines, key=lambda line: (
                line["line_id"] not in exact, -scores.get(line["line_id"], 0), line["sequence_no"],
            ))[:2]
            result.extend(self.citation(sid, line) for line in selected)
        return result

    def citation(self, sid, line):
        return {"section_id": sid, "line_id": line["line_id"], "speaker": self.corpus.speaker(line),
                "type": line["line_type"], "text": line["text"]}
