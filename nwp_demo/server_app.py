"""ServerApp: FedAvg for next-word prediction, wrapped in a Dichtheitsprüfung probe run.

The training itself is unchanged. The Grid is wrapped in ``AuditGrid`` so every
client update is recorded as the server sees it. After each round the NWP attack
(Suliman & Leith 2023) runs on that round's updates and the result goes to the
live dashboard; at the end a JSON report is written to
``<audit-dir>/<run-id>/report.json``.
"""

from logging import INFO
from pathlib import Path

from flwr.app import ArrayRecord, Context, MetricRecord
from flwr.common.logger import log
from flwr.serverapp import Grid, ServerApp

from dichtheitspruefung import AuditGrid
from dichtheitspruefung.report import build_report, format_report, ground_truth_of, write_report
from nwp_demo.reporting import DashboardReporter, ProbeFedAvg, save_global_model
from nwp_demo.task import (
    accuracy, audit_target, evaluate, ground_truth, model_from_arrays,
    pretrained_model, public_messages,
)

app = ServerApp()
TEST_MESSAGES = public_messages(500, seed=8)  # held-out public text


@app.main()
def main(grid: Grid, context: Context) -> None:
    cfg = context.run_config
    audit_dir = str(cfg.get("audit-dir", ""))
    run_dir = Path(audit_dir).expanduser().resolve() / str(context.run_id) if audit_dir else None
    num_rounds = int(cfg["num-server-rounds"])
    reporter = DashboardReporter(str(cfg.get("dashboard-url", "")), context.run_id)
    reporter.send("start", num_rounds=num_rounds, run_config=dict(cfg))

    def evaluate_global(server_round: int, arrays: ArrayRecord) -> MetricRecord:
        """Test the global model on held-out public text; share it with the dashboard."""
        weights = {k: v.numpy() for k, v in arrays.to_torch_state_dict().items()}
        model = model_from_arrays(weights)
        metrics = {"test_loss": evaluate(model, TEST_MESSAGES),
                   "test_accuracy": accuracy(model, TEST_MESSAGES)}
        if run_dir is not None:
            save_global_model(weights, run_dir, server_round)
        reporter.send("global", round=server_round, **metrics)
        return MetricRecord(metrics)

    audit_grid = AuditGrid(grid)
    strategy = ProbeFedAvg(
        audit_grid,
        audit_target(),
        lambda record: ground_truth_of(record, ground_truth),
        # A DP noise level is public; an attacker would use it for the cutoff too.
        noise_std=float(cfg.get("local-dp-sigma", 0.0)),
        reporter=reporter,
        fraction_train=float(cfg["fraction-train"]),
        fraction_evaluate=1.0,
    )
    strategy.start(
        grid=audit_grid,
        initial_arrays=ArrayRecord(pretrained_model().state_dict()),
        num_rounds=num_rounds,
        evaluate_fn=evaluate_global,
    )

    report = build_report(strategy.findings, dict(cfg), audit_grid.failed_replies)
    if run_dir is not None:
        for record in audit_grid.records:
            record.save(run_dir / "server")
        log(INFO, "Dichtheitsprüfung report: %s", write_report(report, run_dir / "report.json"))
    reporter.send("audit", summary=report["summary"])
    reporter.send("finish")
    log(INFO, "\n%s", format_report(report))
