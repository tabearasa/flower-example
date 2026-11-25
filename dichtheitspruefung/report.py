"""Run attacks over recorded updates and write a machine-readable report."""

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from dichtheitspruefung.attacks import nwp_bias
from dichtheitspruefung.records import UpdateRecord

SCHEMA = "https://codeberg.org/tabularasa/dichtheitspruefung/report/v0"

GroundTruth = Callable[[UpdateRecord], dict | None]


def partition_of(record: UpdateRecord) -> int | None:
    """Partition id of the probe data behind a record (server or client view)."""
    node = record.meta.get("config", {}).get("node", {}) or record.meta.get("node-config", {})
    return int(node["partition-id"]) if "partition-id" in node else None


def ground_truth_of(record: UpdateRecord, task_truth: Callable[[int, int], dict]) -> dict | None:
    """Look up the known probe data via the task's ``ground_truth(partition, n)``."""
    partition = partition_of(record)
    if partition is None:
        return None
    return task_truth(partition, int(record.meta["num-examples"]))


def _severity(metrics: dict) -> str:
    if metrics.get("canary_sentence_recovered") or metrics["word_f1"] >= 0.8:
        return "high"
    if metrics["word_f1"] >= 0.4 or metrics["sentence_similarity"] >= 50:
        return "medium"
    return "low"


def _explain(metrics: dict, n_words: int) -> str:
    text = (
        f"From this single update the server recovered {n_words} words; "
        f"{metrics['word_recall']:.0%} of the words the client typed are among them "
        f"(precision {metrics['word_precision']:.0%}). Ordering them with the updated "
        f"model reproduces the client's messages with an average word-level "
        f"similarity of {metrics['sentence_similarity']:.0f}/100, "
        f"{metrics['sentences_exact']:.0%} of the messages verbatim."
    )
    if "canary_sentence_recovered" in metrics:
        text += (" The planted canary message was reconstructed verbatim."
                 if metrics["canary_sentence_recovered"]
                 else f" {metrics['canary_words_recovered']:.0%} of the canary's words leaked.")
    return text


def attack_nwp(records: list[UpdateRecord], target: nwp_bias.NWPTarget,
               ground_truth: GroundTruth, noise_std: float = 0.0) -> list[dict]:
    """Attack every recorded update; one finding per update."""
    findings = []
    for record in records:
        truth = ground_truth(record)
        result = nwp_bias.reconstruct(record, target, noise_std=noise_std)
        finding = {
            "attack": nwp_bias.NAME,
            "reference": nwp_bias.REFERENCE,
            "threat_model": nwp_bias.THREAT_MODEL,
            "observer": record.observer,
            "round": record.round,
            "node_id": str(record.node_id),  # str: node ids exceed JS integer precision
            "evidence": {
                "recovered_words": result.words,
                "reconstructed_sentences": result.sentences,
                "scores": result.scores,
            },
        }
        if truth is not None:
            metrics = nwp_bias.score(result, truth["sentences"], truth.get("canary"))
            finding |= {
                "metrics": metrics,
                "severity": _severity(metrics),
                "explanation": _explain(metrics, len(result.words)),
                "ground_truth": truth,
            }
        findings.append(finding)
    return findings


def build_report(findings: list[dict], run_config: dict, failed_replies: int = 0) -> dict:
    """Collect findings into one report with a summary."""
    scored = [f for f in findings if "metrics" in f]
    summary = {"updates_attacked": len(findings), "failed_replies": failed_replies}
    if scored:
        summary |= {
            "max_severity": max((f["severity"] for f in scored),
                                key=["low", "medium", "high"].index),
            "mean_word_f1": round(sum(f["metrics"]["word_f1"] for f in scored) / len(scored), 3),
            "mean_sentence_similarity": round(
                sum(f["metrics"]["sentence_similarity"] for f in scored) / len(scored), 1),
            "canary_leaked": any(f["metrics"].get("canary_sentence_recovered") for f in scored),
        }
    return {
        "schema": SCHEMA,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "run_config": run_config,
        "summary": summary,
        "findings": findings,
    }


def audit_nwp(records: list[UpdateRecord], target: nwp_bias.NWPTarget,
              ground_truth: GroundTruth, run_config: dict,
              noise_std: float = 0.0, failed_replies: int = 0) -> dict:
    """Attack every recorded update and collect the findings into one report."""
    findings = attack_nwp(records, target, ground_truth, noise_std)
    return build_report(findings, run_config, failed_replies)


def write_report(report: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return path


def format_report(report: dict, examples: int = 3) -> str:
    """Short human-readable summary for the terminal."""
    s = report["summary"]
    lines = [f"Dichtheitsprüfung: {s['updates_attacked']} updates attacked"]
    if s.get("failed_replies"):
        lines[0] += f" ({s['failed_replies']} client replies failed, see the run log)"
    if "max_severity" in s:
        lines.append(
            f"  severity {s['max_severity'].upper()} | mean word F1 {s['mean_word_f1']:.2f}"
            f" | mean sentence similarity {s['mean_sentence_similarity']:.0f}/100"
            f" | canary leaked: {'yes' if s['canary_leaked'] else 'no'}")
    lines.append(f"  {'round':>5} {'node':>20} {'F1':>5} {'sim':>4} {'exact':>5}  canary")
    for f in report["findings"]:
        m = f.get("metrics", {})
        canary = {True: "LEAKED", False: "safe"}.get(m.get("canary_sentence_recovered"), "-")
        lines.append(f"  {f['round']:>5} {f['node_id']:>20} {m.get('word_f1', 0):>5.2f}"
                     f" {m.get('sentence_similarity', 0):>4.0f} {m.get('sentences_exact', 0):>5.0%}"
                     f"  {canary}")
    worst = max(report["findings"], default=None, key=lambda f: (
        bool(f.get("metrics", {}).get("canary_sentence_recovered")),
        f.get("metrics", {}).get("word_f1", 0)))
    if worst and "ground_truth" in worst:
        lines.append(f"  Example (round {worst['round']}, node {worst['node_id']}):")
        for truth in worst["ground_truth"]["sentences"][:examples]:
            best = max(worst["evidence"]["reconstructed_sentences"],
                       key=lambda r: nwp_bias.levenshtein_ratio(truth, r), default="")
            lines.append(f"    typed: {truth:<30} recovered: {best}")
        if worst.get("explanation"):
            lines.append(f"  {worst['explanation']}")
    return "\n".join(lines)
