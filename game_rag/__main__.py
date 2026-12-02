import argparse
import json
from pathlib import Path

from .corpus import Corpus, DEMO, make_chunks


def main():
    parser = argparse.ArgumentParser(prog="python -m game_rag")
    parser.add_argument("--source", type=Path, default=DEMO, help="Stage JSON file or directory")
    commands = parser.add_subparsers(dest="command", required=True)
    chunk = commands.add_parser("chunk")
    chunk.add_argument("--output", type=Path)
    args = parser.parse_args()
    corpus = Corpus(args.source)
    children = make_chunks(corpus)
    counts = [c["token_count"] for c in children]
    stats = {
        "encoding": "o200k_base", "parents": len(corpus.scenes), "children": len(children),
        "records": len(corpus.lines), "tokens": sum(counts),
        "overlaps": sum(len(c["overlap_line_ids"]) for c in children),
        "outside_target": sum(not 150 <= count <= 300 for count in counts),
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({
            "stats": stats, "parents": list(corpus.scenes.values()), "children": children,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
