"""Server-side adapter: a Grid wrapper that sees every update like the server does.

Wrap the Grid handed to ``@app.main()`` and pass the wrapper to the strategy::

    grid = AuditGrid(grid)
    strategy.start(grid=grid, ...)
    grid.records  # one UpdateRecord per (round, node)

Nothing in the strategy changes. The wrapper pairs each outgoing train message
(the global model) with the reply from the same node (the client's model), which
is exactly what an honest-but-curious server can observe. With Secure Aggregation
the server only sees the sum, and so does this wrapper.
"""

from collections.abc import Iterable

from flwr.app import Message, MessageType, RecordDict
from flwr.supercore.run import Run
from flwr.serverapp import Grid

from dichtheitspruefung.records import UpdateRecord, arrays_of, round_of


class AuditGrid(Grid):
    """Delegates to the real Grid and records (sent model, received model) pairs."""

    def __init__(self, inner: Grid) -> None:
        self.inner = inner
        self.records: list[UpdateRecord] = []
        self.failed_replies = 0  # train replies that came back with an error
        # node_id -> (round, global model sent); a node has one open train task at a time
        self._sent: dict[int, tuple[int, dict]] = {}

    # --- recording ---------------------------------------------------------------

    def _remember(self, messages: Iterable[Message]) -> list[Message]:
        messages = list(messages)
        for msg in messages:
            if msg.metadata.message_type == MessageType.TRAIN and "arrays" in msg.content:
                self._sent[msg.metadata.dst_node_id] = (
                    round_of(msg), arrays_of(msg.content["arrays"]))
        return messages

    def _observe(self, replies: Iterable[Message]) -> list[Message]:
        replies = list(replies)
        for reply in replies:
            if reply.metadata.message_type != MessageType.TRAIN:
                continue
            if reply.has_error():
                self.failed_replies += 1
                self._sent.pop(reply.metadata.src_node_id, None)
                continue
            sent = self._sent.pop(reply.metadata.src_node_id, None)
            content = reply.content
            if sent is None or "arrays" not in content.array_records:
                continue
            server_round, before = sent
            metrics = next(iter(content.metric_records.values()), {})
            self.records.append(
                UpdateRecord(
                    observer="server",
                    run_id=reply.metadata.run_id,
                    round=server_round,
                    node_id=reply.metadata.src_node_id,
                    before=before,
                    after=arrays_of(content["arrays"]),
                    meta={
                        "num-examples": int(metrics.get("num-examples", 0)),
                        # Probe-run only: lets the audit look up the known test data.
                        "config": {
                            name: dict(rec) for name, rec in content.config_records.items()
                        },
                    },
                )
            )
        return replies

    # --- Grid interface (delegation) ---------------------------------------------

    def set_run(self, run: Run) -> None:
        self.inner.set_run(run)

    @property
    def run(self) -> Run:
        return self.inner.run

    def create_message(self, content: RecordDict, message_type: str, dst_node_id: int,
                       group_id: str, ttl: float | None = None) -> Message:
        return self.inner.create_message(content, message_type, dst_node_id, group_id, ttl)

    def get_node_ids(self) -> Iterable[int]:
        return self.inner.get_node_ids()

    def get_nodes(self):
        return self.inner.get_nodes()

    def push_messages(self, messages: Iterable[Message]) -> Iterable[str]:
        return self.inner.push_messages(self._remember(messages))

    def pull_messages(self, message_ids: Iterable[str]) -> Iterable[Message]:
        return self._observe(self.inner.pull_messages(message_ids))

    def send_and_receive(self, messages: Iterable[Message], *,
                         timeout: float | None = None) -> Iterable[Message]:
        replies = self.inner.send_and_receive(self._remember(messages), timeout=timeout)
        return self._observe(replies)
