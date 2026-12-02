import argparse
import json
from pathlib import Path

from .corpus import Corpus, DEMO, STORY_SCOPES, make_chunks


def chunk_demo(source, output):
    corpus = Corpus(source or DEMO)
    children = make_chunks(corpus)
    counts = [c["token_count"] for c in children]
    stats = {
        "encoding": "o200k_base", "parents": len(corpus.scenes), "children": len(children),
        "records": len(corpus.lines), "tokens": sum(counts),
        "overlaps": sum(len(c["overlap_line_ids"]) for c in children),
        "outside_target": sum(not 150 <= count <= 300 for count in counts),
        **corpus.story_counts(children),
    }
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({
            "stats": stats, "parents": list(corpus.scenes.values()), "children": children,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats))


def main():
    parser = argparse.ArgumentParser(prog="python -m game_rag")
    parser.add_argument("--source", type=Path, help="Story JSON file or directory")
    parser.add_argument("--images", type=Path, help="Directory containing reference images")
    commands = parser.add_subparsers(dest="command", required=True)
    chunk = commands.add_parser("chunk", help="Reproduce the o200k_base chunking experiment")
    chunk.add_argument("--output", type=Path)
    commands.add_parser("build-index", help="Build configured FAISS indexes")
    evaluate = commands.add_parser("evaluate", help="Run labeled retrieval evaluation")
    evaluate.add_argument("--cases", type=Path)
    inspect = commands.add_parser("query", help="Search text, a screenshot, or both")
    inspect.add_argument("question", nargs="?", default="")
    inspect.add_argument("--image", type=Path)
    inspect.add_argument("--top-k", type=int, choices=range(1, 9), default=5)
    inspect.add_argument("--scope", choices=STORY_SCOPES, default="all")
    args = parser.parse_args()
    if args.command == "chunk":
        chunk_demo(args.source, args.output)
        return

    from .models import ModelError
    from .service import AgentLoop, open_retriever
    from .vision import read_image

    try:
        engine, tokenizer = open_retriever(args.source, args.images, load_index=args.command != "build-index")
        try:
            if args.command == "build-index":
                built = {}
                if engine.vision.vector is None and engine.models.visual:
                    parser.error("VISUAL_EMBED is configured, but no reference images or visual descriptions were found")
                if engine.story.vector is not None:
                    built["text_vectors"] = engine.story.build_index()
                if engine.vision.vector is not None:
                    built["visual_vectors"] = engine.vision.build_index()
                if not built:
                    parser.error("Configure TEXT_EMBED or VISUAL_EMBED before building indexes")
                built["tokenizer"] = tokenizer
                built["chunks_outside_target"] = sum(
                    not 150 <= chunk["token_count"] <= 300 for chunk in engine.story.chunks
                )
                print(json.dumps(built))
            elif args.command == "evaluate":
                from .evaluate import DEFAULT_CASES, evaluate
                print(json.dumps(evaluate(engine, args.cases or DEFAULT_CASES), indent=2))
            else:
                if not args.question.strip() and not args.image:
                    parser.error("Supply a question or --image")
                if len(args.question) > 1500:
                    parser.error("Question exceeds 1500 characters")
                image = read_image(args.image.read_bytes()) if args.image else None
                result = AgentLoop(engine).answer(args.question.strip(), image, args.top_k, args.scope)
                print(json.dumps(result, indent=2))
        finally:
            engine.models.close()
    except (KeyError, OSError, ValueError, ModelError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
