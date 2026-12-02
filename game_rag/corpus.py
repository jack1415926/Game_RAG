"""Load stage JSON files and retain complete source scenes."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "data" / "demo"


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
            raise ValueError(f"No stage JSON files in {source}")
        self.characters, self.environments, self.assets, self.scenes = {}, {}, {}, {}
        self.lines = {}
        stages = set()
        for path in paths:
            data = read_json(path)
            chapter, stage = data["chapter"], data["stage"]
            if stage["stage_id"] in stages:
                raise ValueError(f"Duplicate stage ID: {stage['stage_id']}")
            stages.add(stage["stage_id"])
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
            for scene in stage["scenes"]:
                sid = scene["section_id"]
                if sid in self.scenes:
                    raise ValueError(f"Duplicate scene ID: {sid}")
                self.scenes[sid] = {
                    "chapter_id": chapter["chapter_id"], "chapter_title": chapter["chapter_title"],
                    "stage_id": stage["stage_id"], "stage_title": stage["stage_title"], **scene,
                }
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
        prefix = f"章节：{scene['chapter_title']}\n关卡：{scene['stage_title']}\n场景：{scene['title']}\n\n"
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
                "environment_id": scene["environment_id"],
                "character_ids": list(dict.fromkeys(
                    line["speaker_id"] for line in carried + core if line["line_type"] == "dialogue"
                )),
                "original_line_ids": [line["line_id"] for line in core],
                "overlap_line_ids": [line["line_id"] for line in carried],
                "index_text": text, "token_count": count_tokens(text),
            })
            start, ordinal = end, ordinal + 1
    return children
