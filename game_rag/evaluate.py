"""Evaluate retrieval and final answers with labeled queries."""
from io import BytesIO
from math import ceil
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from PIL import Image, ImageEnhance

from .corpus import ROOT, read_json
from .search import compact
from .service import AgentLoop
from .vision import read_image


DEFAULT_CASES = ROOT / "data" / "eval" / "fogtide.json"


def evaluate(engine, cases_path):
    cases = read_json(cases_path)
    agent = AgentLoop(engine)
    metrics = {}
    rows = []

    def score(name, value):
        metrics.setdefault(name, []).append(value)

    for case in cases:
        image = None
        if "image" in case:
            image = read_image((Path(cases_path).parent / case["image"]).read_bytes())
        elif "demo_asset" in case:
            source = engine.vision.paths[case["demo_asset"]]
            image = read_image(source.read_bytes()).resize((820, 461), Image.Resampling.LANCZOS)
            buffer = BytesIO()
            ImageEnhance.Brightness(image).enhance(0.88).save(buffer, format="JPEG", quality=72)
            image = read_image(buffer.getvalue())
        start = perf_counter()
        result = agent.answer(case.get("question", ""), image, scope=case.get("scope", "all"))
        ms = (perf_counter() - start) * 1000
        score("latency_ms", ms)
        sections = [s["section_id"] for s in result["sections"]]
        images = [a["asset_id"] for a in result["images"]]
        for name, hits, label in (
            ("section", sections, "sections"),
            ("image", images, "images"),
        ):
            expected = set(case.get(label, []))
            if expected:
                score(f"{name}_recall@5", len(expected.intersection(hits[:5])) / len(expected))
                score(f"{name}_mrr", next((1 / i for i, hit in enumerate(hits, 1) if hit in expected), 0))
        for name, field in (("character", "character_ids"), ("environment", "environment_ids")):
            if case.get(field):
                score(f"{name}_top1_accuracy",
                      bool(result["clues"][field] and result["clues"][field][0] in case[field]))
        answered = result["mode"] != "insufficient"
        expected_sections = set(case.get("answer_sections", case.get("sections", [])))
        answer_sections = set(result["answer_section_ids"])
        expected_facts = case.get("answer_contains", [])
        if "evidence_status" in case:
            score("evidence_status_accuracy", result["evidence"]["status"] == case["evidence_status"])
        if "answerable" in case or expected_sections or expected_facts:
            expected_answered = case.get("answerable", True)
            answer = compact(result["answer"])
            correct_facts = all(compact(fact) in answer for fact in expected_facts)
            score("answer_accuracy", answered == expected_answered and (
                not answered or (correct_facts and (not expected_sections or bool(answer_sections & expected_sections)))
            ))
            if expected_facts:
                score("answer_fact_accuracy", answered and correct_facts)
            if expected_answered and case.get("answer_sections"):
                score("answer_section_recall", len(answer_sections & expected_sections) / len(expected_sections))
        citations = result["citations"] if answered else []
        if case.get("line_ids"):
            found = {c["line_id"] for c in citations}
            score("labeled_quote_recall", len(found.intersection(case["line_ids"])) / len(case["line_ids"]))
        if case.get("citation_character_ids"):
            speakers = [engine.corpus.lines[quote["line_id"]][1]["speaker_id"] for quote in citations]
            score("citation_speaker_accuracy", bool(speakers) and all(
                speaker in case["citation_character_ids"] for speaker in speakers
            ))
        for quote in citations:
            sid, line = engine.corpus.lines[quote["line_id"]]
            score("citation_fidelity", sid == quote["section_id"] and line["text"] == quote["text"]
                  and engine.corpus.speaker(line) == quote["speaker"])
        rows.append({
            "id": case["id"], "sections": sections, "images": images, "ms": round(ms, 2),
            "answer_mode": result["mode"], "answer_sections": result["answer_section_ids"],
            "evidence": result["evidence"], "citation_line_ids": [quote["line_id"] for quote in citations],
        })
    summary = {name: round(mean(values), 4) for name, values in metrics.items()}
    if "latency_ms" in metrics:
        durations = sorted(metrics["latency_ms"])
        summary["latency_p50_ms"] = round(median(durations), 2)
        summary["latency_p95_ms"] = round(durations[ceil(0.95 * len(durations)) - 1], 2)
    return {"cases": len(rows), "metrics": summary, "samples_per_metric": {
        name: len(values) for name, values in metrics.items()
    }, "results": rows}
