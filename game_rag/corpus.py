"""Load main stages and independent character stories with complete source scenes."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "data" / "demo"
STORY_SCOPES = ("all", "main", "character_story")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def add_unique(table, key, value, kind):
    if key in table and table[key] != value:
        raise ValueError(f"Conflicting {kind} ID: {key}")
    table[key] = value


class Corpus:
    def __init__(self, source=DEMO):
        source = Path(source)
        paths = sorted(source.glob("*.json")) if source.is_dir() else [source]
        if not paths:
            raise ValueError(f"No story JSON files in {source}")
        self.characters, self.environments, self.assets, self.scenes = {}, {}, {}, {}
        self.lines = {}
        self.character_stories = {}
        stages = set()
        for path in paths:
            data = read_json(path)
            if "character_story" in data:
                if "chapter" in data or "stage" in data:
                    raise ValueError(f"Choose a main stage or character story in {path.name}")
                story = data["character_story"]
                story_id = story["story_id"]
                if story_id in self.character_stories:
                    raise ValueError(f"Duplicate character story ID: {story_id}")
                unlock = story.get("unlock", {})
                if not isinstance(unlock, dict):
                    raise ValueError(f"Invalid unlock metadata for {story_id}")
                if "after_stage_id" in unlock and (not isinstance(unlock["after_stage_id"], str)
                                                     or not unlock["after_stage_id"].strip()):
                    raise ValueError(f"Invalid unlock stage for {story_id}")
                scene_source = story["scenes"]
                self.character_stories[story_id] = {
                    "story_id": story_id, "title": story["title"], "character_id": story["character_id"],
                    "unlock": unlock, "section_ids": [scene["section_id"] for scene in scene_source],
                }
                location = {"source_type": "character_story", "story_id": story_id, "story_unlock": unlock,
                            "story_title": story["title"], "chapter_id": None, "chapter_title": None,
                            "stage_id": None, "stage_title": None}
            else:
                chapter, stage = data["chapter"], data["stage"]
                if stage["stage_id"] in stages:
                    raise ValueError(f"Duplicate stage ID: {stage['stage_id']}")
                stages.add(stage["stage_id"])
                scene_source = stage["scenes"]
                location = {
                    "source_type": "main",
                    "chapter_id": chapter["chapter_id"], "chapter_title": chapter["chapter_title"],
                    "stage_id": stage["stage_id"], "stage_title": stage["stage_title"],
                }
            for records, key, table in (
                (data["characters"], "character_id", self.characters),
                (data["environments"], "environment_id", self.environments),
            ):
                for row in records:
                    add_unique(table, row[key], row, key)
            for row in data["visual_assets"]:
                asset_id = row["asset_id"]
                if asset_id in self.assets:
                    raise ValueError(f"Duplicate asset ID: {asset_id}")
                self.assets[asset_id] = row
            for scene in scene_source:
                sid = scene["section_id"]
                if sid in self.scenes:
                    raise ValueError(f"Duplicate scene ID: {sid}")
                self.scenes[sid] = {**scene, **location}
                last_sequence = None
                for line in scene["dialogues"]:
                    lid, sequence = line["line_id"], line["sequence_no"]
                    if lid in self.lines or (last_sequence is not None and sequence <= last_sequence):
                        raise ValueError(f"Duplicate or out-of-order line: {lid}")
                    if line["line_type"] not in {"dialogue", "narration"} or not line["text"].strip():
                        raise ValueError(f"Invalid dialogue record: {lid}")
                    self.lines[lid] = (sid, line)
                    last_sequence = sequence
        if not self.lines:
            raise ValueError("The corpus must contain at least one story record")
        for scene in self.scenes.values():
            self.environments[scene["environment_id"]]
            for cid in scene["character_ids"]:
                self.characters[cid]
            for aid in scene["visual_asset_ids"]:
                if self.assets[aid]["scene_id"] != scene["section_id"]:
                    raise ValueError(f"Asset {aid} belongs to a different scene")
            for line in scene["dialogues"]:
                if line["line_type"] == "dialogue":
                    self.characters[line["speaker_id"]]
        for asset in self.assets.values():
            self.scenes[asset["scene_id"]]
            self.environments[asset["environment_id"]]
            for cid in asset["character_ids"]:
                self.characters[cid]
        for story in self.character_stories.values():
            self.characters[story["character_id"]]
        self.main_stage_count = len(stages)

    def scene_ids(self, scope):
        if scope not in STORY_SCOPES:
            raise ValueError(f"Invalid story scope: {scope}")
        return None if scope == "all" else {
            sid for sid, scene in self.scenes.items() if scene["source_type"] == scope
        }

    def scene_entities(self, scene_ids):
        characters, environments = set(), set()
        for sid in scene_ids:
            scene = self.scenes[sid]
            characters.update(scene["character_ids"])
            characters.update(line["speaker_id"] for line in scene["dialogues"]
                              if line["line_type"] == "dialogue")
            environments.add(scene["environment_id"])
        return characters, environments

    def story_counts(self, children):
        main_scenes = sum(scene["source_type"] == "main" for scene in self.scenes.values())
        main_chunks = sum(chunk["source_type"] == "main" for chunk in children)
        return {
            "main_stages": self.main_stage_count, "main_sections": main_scenes, "main_chunks": main_chunks,
            "character_stories": len(self.character_stories),
            "character_story_sections": len(self.scenes) - main_scenes,
            "character_story_chunks": len(children) - main_chunks,
        }

    def speaker(self, line):
        if line["line_type"] == "narration":
            return "旁白"
        return self.characters[line["speaker_id"]]["name"]


def token_counter():
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(ROOT / "artifacts" / "tokenizers"))
    import tiktoken

    tokenizer = tiktoken.get_encoding("o200k_base")
    return lambda text: len(tokenizer.encode_ordinary(text))


def make_chunks(corpus, count_tokens=None):
    count_tokens = count_tokens or token_counter()
    children = []
    for sid, scene in corpus.scenes.items():
        if scene["source_type"] == "character_story":
            heading = f"角色故事：{scene['story_title']}"
        else:
            heading = f"章节：{scene['chapter_title']}\n关卡：{scene['stage_title']}"
        prefix = f"{heading}\n场景：{scene['title']}\n\n"
        lines = scene["dialogues"]
        rendered = [f"{corpus.speaker(line)}：{line['text']}" for line in lines]
        # Track the last dialogue across narration-only ranges.
        overlap = [None]
        for i, line in enumerate(lines):
            overlap.append(i if line["line_type"] == "dialogue" else overlap[-1])

        def render(start, end):
            last = overlap[start]
            carried = [] if last is None else [rendered[last]]
            return prefix + "\n".join(carried + rendered[start:end])

        # Minimize out-of-range chunks, then range violation, then deviation from 225.
        n = len(lines)
        best = {n: ((0, 0, 0.0), n)}
        for start in range(n - 1, -1, -1):
            options = []
            for end in range(start + 1, n + 1):
                size = count_tokens(render(start, end))
                outside, distance, deviation = best[end][0]
                options.append((
                    (outside + int(not 150 <= size <= 300),
                     distance + max(150 - size, 0) + max(size - 300, 0),
                     deviation + ((size - 225) / 225) ** 2),
                    end,
                ))
                # Allow slack for token merges near the target and keep an oversized
                # candidate when a whole record or its overlap exceeds the target.
                if size > 320 and end > start + 1:
                    break
            best[start] = min(options)
        start, ordinal = 0, 1
        while start < n:
            end = best[start][1]
            carried = [] if overlap[start] is None else [lines[overlap[start]]]
            core = lines[start:end]
            text = render(start, end)
            children.append({
                "chunk_id": f"{sid}_CHILD_{ordinal:03d}",
                "parent_scene_id": sid, "section_id": sid,
                "chapter_id": scene["chapter_id"], "stage_id": scene["stage_id"],
                "source_type": scene["source_type"],
                "environment_id": scene["environment_id"],
                "character_ids": list(dict.fromkeys(
                    line["speaker_id"] for line in carried + core if line["line_type"] == "dialogue"
                )),
                "original_line_ids": [line["line_id"] for line in core],
                "overlap_line_ids": [line["line_id"] for line in carried],
                "index_text": text, "token_count": count_tokens(text),
            })
            if scene["source_type"] == "character_story":
                children[-1]["story_id"] = scene["story_id"]
            start, ordinal = end, ordinal + 1
    return children
