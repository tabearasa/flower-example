"""Live reporting for the dashboard: training progress and per-round leakage.

``ProbeFedAvg`` is plain FedAvg plus two side effects that never change the
training: after every round it attacks the updates the ``AuditGrid`` recorded
for that round, and it posts what happened to the dashboard.
"""

import json
import urllib.request
from collections.abc import Callable, Iterable
from logging import WARNING
from pathlib import Path

import numpy as np
from flwr.app import ArrayRecord, Message, MetricRecord
from flwr.common.logger import log
from flwr.serverapp.strategy import FedAvg

from dichtheitspruefung import AuditGrid
from dichtheitspruefung.attacks.nwp_bias import NWPTarget, levenshtein_ratio
from dichtheitspruefung.report import attack_nwp


class DashboardReporter:
    """Post JSON events to the dashboard; never let it break a run."""

    def __init__(self, url: str, run_id: int) -> None:
        self.url = url.rstrip("/") + "/api/events" if url else ""
        self.run_id = run_id
        self._warned = False

    def send(self, kind: str, **payload) -> None:
        if not self.url:
            return
        body = json.dumps({"run_id": self.run_id, "kind": kind, **payload}).encode()
        req = urllib.request.Request(
            self.url, data=body, headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=2).close()
        except OSError as err:
            if not self._warned:
                log(WARNING, "Dashboard not reachable at %s (%s)", self.url, err)
                self._warned = True


def _leak_summary(finding: dict) -> dict:
    """The part of a finding the dashboard shows for one node and round."""
    evidence = finding["evidence"]
    leak = {"recovered_words": evidence["recovered_words"]}
    if "metrics" in finding:
        recovered = evidence["reconstructed_sentences"]
        leak |= finding["metrics"] | {"severity": finding["severity"]}
        leak["examples"] = [
            {"typed": t, "recovered": max(recovered, key=lambda r: levenshtein_ratio(t, r),
                                          default="")}
            for t in finding["ground_truth"]["sentences"]
        ]
        leak["canary"] = finding["ground_truth"].get("canary")
    return leak


def _node_metrics(replies: list[Message]) -> dict[int, dict]:
    nodes = {}
    for msg in replies:
        if msg.has_error():
            continue
        metrics = next(iter(msg.content.metric_records.values()), {})
        node = msg.content.config_records.get("node", {})
        nodes[msg.metadata.src_node_id] = {
            "node-id": str(msg.metadata.src_node_id),
            "partition-id": node.get("partition-id"),
            "loss": metrics.get("train_loss", metrics.get("eval_loss")),
            "num-examples": metrics.get("num-examples"),
        }
    return nodes


def _sorted(nodes: Iterable[dict]) -> list[dict]:
    return sorted(nodes, key=lambda n: (n["partition-id"] is None, n["partition-id"]))


class ProbeFedAvg(FedAvg):
    """FedAvg that attacks each round's updates and reports them live."""

    def __init__(self, grid: AuditGrid, target: NWPTarget,
                 ground_truth: Callable, noise_std: float,
                 reporter: DashboardReporter, **kwargs) -> None:
        super().__init__(**kwargs)
        self.audit_grid = grid
        self.target = target
        self.ground_truth = ground_truth
        self.noise_std = noise_std
        self.reporter = reporter
        self.findings: list[dict] = []

    def aggregate_train(self, server_round: int, replies: Iterable[Message]
                        ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        replies = list(replies)
        arrays, metrics = super().aggregate_train(server_round, replies)

        records = [r for r in self.audit_grid.records if r.round == server_round]
        findings = attack_nwp(records, self.target, self.ground_truth, self.noise_std)
        self.findings += findings

        nodes = _node_metrics(replies)
        for record, finding in zip(records, findings):
            node = nodes.get(record.node_id)
            if node is None:
                continue
            node["update_norm"] = float(np.sqrt(sum(
                float(np.sum(d**2)) for d in record.delta.values())))
            node["leak"] = _leak_summary(finding)
        self.reporter.send("train", round=server_round, nodes=_sorted(nodes.values()),
                           failures=sum(m.has_error() for m in replies))
        return arrays, metrics

    def aggregate_evaluate(self, server_round: int, replies: Iterable[Message]
                           ) -> MetricRecord | None:
        replies = list(replies)
        metrics = super().aggregate_evaluate(server_round, replies)
        self.reporter.send("evaluate", round=server_round,
                           nodes=_sorted(_node_metrics(replies).values()),
                           failures=sum(m.has_error() for m in replies))
        return metrics


def save_global_model(arrays: dict, run_dir: Path, server_round: int) -> Path:
    """Latest global model, picked up by the dashboard's live keyboard."""
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "global.npz"
    np.savez(path, __round__=np.array(server_round), **arrays)
    return path
