"""Scene-level retrieval with child chunks, profiles, RRF and parent recovery."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from math import log1p
import re
import unicodedata

from .corpus import make_chunks, token_counter
from .models import ModelError, VectorIndex


QUESTION_WORDS = re.compile(
    r"为什么|为何|为啥|怎么会|怎么|如何|是谁|谁|哪位|什么时候|什么(?:东西|原因|问题)?|多少|哪一天|在哪里|哪里|有没有|是否|会不会|能不能|吗"
)
NAME_QUESTION = re.compile(r"(?:叫|是)(?:什么|哪个)(?:名字|姓名)|谁的(?:名字|姓名)|(?:名字|姓名)(?:叫|是)什么")
NAME_DECLARATION = re.compile(r"名叫|名字是|姓名是|我叫|他叫|她叫|刻着|刻有|署名")
DESTINATION_QUESTION = re.compile(r"(?:送|带|交|放|寄)(?:到|回)(?:哪[里儿]|什么地方)")
DESTINATION = re.compile(r"(?:送|带|交|放|寄)(?:回|到)(?!哪|什么)[^，。！？；,.!?;]{2,}")
CONTEXT_END = re.compile(r"(?:期间|之后|以后|之前|以前|后|时|中|里)$")
ORDINAL_EVENT = re.compile(r"第[一二三四五六七八九十\d]+次")
CLAUSE = re.compile(r"[，。！？、；,.!?;\n]+")
SENTENCE = re.compile(r"[。！？.!?；;\n]+")
REPAIRED_OPENING = r"^(?:本次|这次)?修(?:复|好|正)[^，。]{0,12}(?:后|完毕)[，,]"
PHASE_MARKERS = {
    "opening": (r"调查(?:开始|启动)(?:时|之初)",
                r"(?:开始|启动|着手)(?:了)?调查|先[^，。]{1,24}，再[^。]{0,12}(?:检查|调查)"),
    "investigation": (r"调查(?:中|期间)", r"调查(?:中|期间)|(?:检查|检修|调查)时|隔离[^，。]{1,15}(?:测试|试验)"),
    "repaired": (r"(?:修好|修复(?:完成|验收)?|修正|排除|验收(?:通过|完成)?)(?:之后|以后|后)(?!的)",
                 REPAIRED_OPENING + r"|(?:故障|异常)(?:已经?|已被)?(?:排除|修复|解决)"
                 r"|(?:完成|通过)(?:复核|验收)"),
}
DECISION_QUESTION = re.compile(r"(?:作出?了?|做出?了?)什么(?:决定|安排)|(?:怎么|如何)(?:安排|处理)")
DECISION_ACTION = re.compile(r"暂缓|暂停|维持|禁止|允许|恢复|继续|解除|批准|同意|拒绝|放行|停止|取消|改为|下令|决定")
PENDING = re.compile(r"如果|假如|(?:等|待)(?:你们|查明|通知|确认|修复)|等候|将(?:由|会|再)|准备|计划|尚未|暂未|预计|可能|是否")
CAUSE_QUESTION = re.compile(r"为什么|为何|为啥|怎么会|什么原因(?:导致|造成)?")
CAUSE_DETAIL = re.compile(r"(?:具体)?(?:是)?(?:哪个|哪一处|哪一步|什么)(?:零件|部件|环节|步骤|地方)(?:出(?:了)?(?:什么)?(?:问题|故障))?")
CAUSE_STATEMENT = re.compile(r"原因(?:是|了|在于|就在)|原因[：:]|因为|由于|导致|造成|之所以|所致|问题出在|根源")
CAUSE_HYPOTHESIS = re.compile(r"不要|别把|先别|不能|不是|并非|猜测|怀疑")
CAUSE_CLAUSE = re.compile(r"[，,、]|(?:以后|之后|后)(?=变|出现|留下|多|少|反而|却|才|呈现|显示|卡住)")
FUNCTION_CHARS = frozenset("的了着过在呢吗吧时上中有是却把很也只就它其这那又会")
MIN_QUOTE_CHARS = 4
QUESTION_FILLER = re.compile(
    r"(?:他|她|他们|她们)?(?:承担|负责)什么(?:工作|任务)|作出了?什么决定|当时|具体是|导致"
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
        if len(query) < MIN_QUOTE_CHARS:
            return []
        return [lid for lid, text in self.line_text.items()
                if query in text or (len(text) >= 8 and text in query)]

    def entities(self, query, entries):
        text = compact(query)
        return [key for key, entry in entries.items()
                if any(compact(name) and compact(name) in text
                       for name in (entry["name"], *entry.get("aliases", [])))]

    def question_context(self, query, allowed_scenes):
        titles = {compact(title) for title in re.findall(r"《([^》]+)》", query)}
        titled = {
            sid for sid, scene in self.corpus.scenes.items()
            if titles.intersection(compact(scene.get(key) or "") for key in ("title", "stage_title", "story_title"))
        } if titles else set()
        if titled:
            allowed_scenes = titled if allowed_scenes is None else titled & allowed_scenes
            query = re.sub(r"《[^》]+》(?:中|里|内)?", "", query).strip("，, ")

        head, *following = re.split(r"[，,]", query, maxsplit=1)
        rest = following[0] if following else ""
        for phase, (query_marker, _) in PHASE_MARKERS.items():
            match = re.search(query_marker, head)
            if match is None:
                continue
            subject = head[:match.start()].strip()
            if QUESTION_WORDS.search(subject) or ORDINAL_EVENT.fullmatch(subject):
                continue
            question = "，".join(part.strip() for part in (head[match.end():], rest) if part.strip())
            if not QUESTION_WORDS.search(question):
                continue
            words = set(terms(subject))
            candidates = self.corpus.scenes if allowed_scenes is None else allowed_scenes
            located = None if not words else {
                sid for sid in candidates
                if len(words & self.scene_terms[sid]) >= len(words) * 0.6
            }
            return question, allowed_scenes, located, phase
        tail = CONTEXT_END.search(head.strip()) if rest else None
        if tail and not QUESTION_WORDS.search(head):
            words = set(terms(head.strip()[:tail.start()]))
            if len(words) >= 3:
                if ORDINAL_EVENT.match(head):
                    return rest, allowed_scenes, None, None
                candidates = self.corpus.scenes if allowed_scenes is None else allowed_scenes
                located = {sid for sid in candidates if len(words & self.scene_terms[sid]) >= len(words) * 0.6}
                if located:
                    return rest, allowed_scenes, located, None
        return query, allowed_scenes, None, None

    def temporal_passages(self, question, phase, scene_ids, context_scenes):
        marker = re.compile(PHASE_MARKERS[phase][1])
        repaired = re.compile(PHASE_MARKERS["repaired"][1])
        decision = DECISION_QUESTION.search(question)
        subject, separator, topic = question.partition("对")
        if not separator or len(subject) > 12:
            subject, topic = "", question
        topic_words = set(terms(DECISION_QUESTION.sub(" ", topic).rsplit("的", 1)[-1]))
        actors = set(self.entities(question, self.corpus.characters))
        details = {}
        for sid in scene_ids:
            if context_scenes is not None and sid not in context_scenes:
                continue
            scene = self.corpus.scenes[sid]
            passages = [
                (line, sentence) for line in scene["dialogues"] for sentence in SENTENCE.split(line["text"])
                if sentence and not PENDING.search(sentence)
            ]
            in_phase = next((i for i, (_, sentence) in enumerate(passages) if marker.search(sentence)), None)
            summary = scene.get("summary", "").strip()
            phase_in_summary = (
                re.match(REPAIRED_OPENING, summary) if phase == "repaired"
                else marker.search(summary) and not PENDING.search(summary)
            )
            if in_phase is None and not phase_in_summary:
                continue
            if phase == "repaired" and in_phase is not None and not phase_in_summary:
                passages = passages[in_phase:]
            elif phase != "repaired":
                end = next((i for i, (_, sentence) in enumerate(passages) if repaired.search(sentence)), len(passages))
                start = 0
                if phase == "investigation" and in_phase is not None and not phase_in_summary:
                    first_line = passages[in_phase][0]
                    start = next(i for i, (line, _) in enumerate(passages) if line is first_line)
                passages = passages[start:end]
            matches = defaultdict(list)
            for line, sentence in passages:
                sentence_terms = set(terms(sentence))
                if decision:
                    relevant = subject in (self.corpus.speaker(line) + sentence)
                    overlaps = len(topic_words & sentence_terms)
                    answers = (
                        relevant and topic_words and overlaps >= max(1, len(topic_words) * 0.6)
                        and DECISION_ACTION.search(sentence)
                    )
                else:
                    relevant = not actors or line["speaker_id"] in actors or actors.intersection(
                        self.entities(sentence, self.corpus.characters)
                    )
                    answers = relevant and self.supports_question(question, sentence_terms)
                if answers:
                    matches[line["line_id"]].append(sentence.strip())
            if matches:
                details[sid] = matches
        return details

    def requested_details(self, query, scene_ids):
        name_question = NAME_QUESTION.search(query)
        destination_question = DESTINATION_QUESTION.search(query)
        if not (name_question or destination_question):
            return None
        words = set(terms(query))
        supported = {}
        for sid in scene_ids:
            matches = []
            for line in self.corpus.scenes[sid]["dialogues"]:
                for fragment in CLAUSE.split(line["text"]):
                    if len(words & set(terms(fragment))) < 2:
                        continue
                    if name_question:
                        declaration = NAME_DECLARATION.search(fragment)
                        if declaration and self.entities(fragment[declaration.end():], self.corpus.characters):
                            matches.append(line["line_id"])
                            break
                    elif DESTINATION.search(fragment):
                        matches.append(line["line_id"])
                        break
            if matches:
                supported[sid] = matches
        return supported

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

    def text_search(self, query, use_dense=True, allowed_scenes=None, *,
                    embedding_fallbacks=None, fallback_route="text_to_text"):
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
        if QUESTION_WORDS.search(query):
            lines = self.line_bm25.scores(query)
            if allowed_scenes is not None:
                lines = {lid: score for lid, score in lines.items() if self.corpus.lines[lid][0] in allowed_scenes}
            routes["passages"] = (1.25, [self.corpus.lines[lid][0] for lid in ranked(lines)])
        dense_ids = []
        dense_support = []
        if use_dense and self.vector and self.vector.index is not None:
            try:
                vector, = self.models.text.embed([query])
                limit = 30 if allowed_scenes is None else len(self.vector.ids)
                hits = self.vector.search_with_scores(vector, limit)
            except ModelError as exc:
                if embedding_fallbacks is not None:
                    embedding_fallbacks[fallback_route] = str(exc)
                return routes, dense_ids, dense_support
            scene_scores = {}
            for key, score in hits:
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

    def ocr_routes(self, text, allowed_scenes, embedding_fallbacks=None):
        routes, dense_ids, dense_support = self.text_search(
            text, allowed_scenes=allowed_scenes, embedding_fallbacks=embedding_fallbacks, fallback_route="ocr_to_text"
        )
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
        query = re.sub(r"拆(?:了)?下来|拆下", "取出", normalize(query))
        query = QUESTION_FILLER.sub(" ", query)
        parts = [part for clause in CLAUSE.split(query) for part in QUESTION_WORDS.split(clause)]
        names = [
            normalize(name) for key in self.entities(query, self.corpus.characters)
            for name in (self.corpus.characters[key]["name"], *self.corpus.characters[key].get("aliases", []))
            if name
        ]
        subjects = re.compile("|".join(map(re.escape, sorted(names, key=len, reverse=True)))) if names else None
        if subjects:
            parts = [subjects.sub(" ", part) for part in parts]
        parts = [re.sub(r"^[他她]?在([^后]+)后", r"\1 ", part.strip()) for part in parts]
        parts = [re.sub(r"^(?:在|是)(?=.)|(?:里是|里|是|了)$", "", part) for part in parts]
        claims = [set(terms(part)) for part in parts if compact(part) not in {"", "的", "是", "在"}]
        shared = [len(words & evidence_terms) for words in claims]
        return bool(claims) and all(
            count >= max(1, len(words) * 0.40) for count, words in zip(shared, claims)
        ) and sum(shared) >= sum(map(len, claims)) * 0.55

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

    def causal_evidence(self, query, allowed_scenes):
        parts = [part.strip() for part in SENTENCE.split(query) if part.strip()]
        if not parts or not CAUSE_QUESTION.search(parts[0]) or any(
            not CAUSE_DETAIL.fullmatch(part) for part in parts[1:]
        ):
            return None
        symptoms = []
        for part in CAUSE_CLAUSE.split(CAUSE_QUESTION.sub("，", parts[0])):
            chars = set(compact(part)) - FUNCTION_CHARS
            if len(chars) >= 2:
                symptoms.append(chars)
        if not symptoms or len(set().union(*symptoms)) < 5:
            return None

        scene_ids = self.corpus.scenes if allowed_scenes is None else allowed_scenes
        candidates = {}
        for sid in scene_ids:
            lines = self.corpus.scenes[sid]["dialogues"]
            for i, line in enumerate(lines):
                if not any(
                    CAUSE_STATEMENT.search(sentence) and not (PENDING.search(sentence) or CAUSE_HYPOTHESIS.search(sentence))
                    for sentence in SENTENCE.split(line["text"])
                ):
                    continue
                window = lines[max(0, i - 2):i + 3]
                chars = set(compact(" ".join(self.corpus.speaker(row) + row["text"] for row in window)))
                coverage = [len(group & chars) / len(group) for group in symptoms]
                score = sum(coverage) / len(coverage)
                if min(coverage) >= 2 / 3 and score >= 0.75:
                    if sid not in candidates or score > candidates[sid][0]:
                        candidates[sid] = score, line["line_id"]
        ordered = sorted(candidates, key=lambda sid: (-candidates[sid][0], sid))
        if not ordered or (len(ordered) > 1 and candidates[ordered[0]][0] - candidates[ordered[1]][0] < 0.06):
            return None
        sid = ordered[0]
        return sid, candidates[sid][1]

    def rerank(self, query, scene_ids):
        if self.models.rerank and query and len(scene_ids) > 1:
            scores = self.line_bm25.scores(query)
            indexes = self.models.rerank.rank(query, [self.rerank_passages(sid, scores) for sid in scene_ids])
            return [scene_ids[index] for index in indexes]
        return scene_ids

    def rerank_passages(self, sid, scores):
        scene = self.corpus.scenes[sid]
        header = "\n".join(filter(None, (scene.get("stage_title"), scene.get("story_title"), scene["title"])))
        excerpts = sorted(scene["dialogues"], key=lambda line: -scores.get(line["line_id"], 0))
        parts = [header, scene.get("summary", "")[:650]]
        parts.extend(f"{self.corpus.speaker(line)}：{line['text']}" for line in excerpts)
        return "\n".join(parts)[:3500]

    def citations(self, query, scene_ids, phrases=(), preferred_lines=(), target_characters=(), excerpts=None):
        exact = {lid for phrase in (query, *phrases) for lid in self.exact_lines(phrase)}
        exact.update(phrase.strip() for phrase in phrases if phrase.strip() in self.corpus.lines)
        preferred = set(preferred_lines)
        scores = self.line_bm25.scores(query)
        subquestions = [part for part in re.split(r"[?？]", query) if QUESTION_WORDS.search(part)]
        clause_scores = [self.line_bm25.scores(part) for part in subquestions] if len(subquestions) > 1 else []
        result = []
        for sid in scene_ids:
            lines = self.corpus.scenes[sid]["dialogues"]
            if excerpts is not None:
                lines = [line for line in lines if line["line_id"] in excerpts]
            if target_characters:
                lines = [line for line in lines if line["speaker_id"] in target_characters
                         or line["line_id"] in exact or line["line_id"] in preferred]
            clause_best = set()
            for scores_by_clause in clause_scores:
                best = max(lines, key=lambda line: scores_by_clause.get(line["line_id"], 0), default=None)
                if best and best["line_id"] in scores_by_clause:
                    clause_best.add(best["line_id"])
            selected = sorted(lines, key=lambda line: (
                line["line_id"] not in exact, line["line_id"] not in preferred,
                line["line_id"] not in clause_best, -scores.get(line["line_id"], 0), line["sequence_no"],
            ))[:2]
            for line in selected:
                quote = self.citation(sid, line)
                if excerpts is not None:
                    quote["excerpt"] = "。".join(excerpts[line["line_id"]])
                result.append(quote)
        return result

    def citation(self, sid, line):
        return {"section_id": sid, "line_id": line["line_id"], "speaker": self.corpus.speaker(line),
                "type": line["line_type"], "text": line["text"]}
