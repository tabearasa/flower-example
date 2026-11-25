"""Client-side adapter: a Flower mod that records what a client really transmits.

Put it first in ``ClientApp(mods=[...])`` so it wraps every other mod: it then
sees the reply after local training *and* after clipping / local DP noise, i.e.
the exact bytes that leave the client.
"""

from logging import WARNING
from pathlib import Path

from flwr.app import Context, Message, MessageType
from flwr.clientapp.typing import ClientAppCallable
from flwr.common.logger import log

from dichtheitspruefung.records import UpdateRecord, arrays_of, round_of


def audit_dir(context: Context) -> Path | None:
    """The run config key ``audit-dir`` switches recording on (empty = off)."""
    value = str(context.run_config.get("audit-dir", ""))
    return Path(value).expanduser().resolve() if value else None


def record_update_mod(msg: Message, context: Context, call_next: ClientAppCallable) -> Message:
    """Record (received model, sent model) for every train message."""
    reply = call_next(msg, context)
    directory = audit_dir(context)
    if (
        directory is None
        or msg.metadata.message_type != MessageType.TRAIN
        or reply.has_error()
        or "arrays" not in msg.content.array_records
        or "arrays" not in reply.content.array_records
    ):
        return reply

    metrics = next(iter(reply.content.metric_records.values()), {})
    record = UpdateRecord(
        observer="client",
        run_id=msg.metadata.run_id,
        round=round_of(msg),
        node_id=int(context.node_id),
        before=arrays_of(msg.content["arrays"]),
        after=arrays_of(reply.content["arrays"]),
        meta={
            "num-examples": int(metrics.get("num-examples", 0)),
            "node-config": dict(context.node_config),
        },
    )
    try:
        record.save(directory / str(msg.metadata.run_id) / "client")
    except OSError as err:
        log(WARNING, "Dichtheitsprüfung: could not store client update (%s)", err)
    return reply
