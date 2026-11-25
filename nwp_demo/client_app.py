"""ClientApp: a phone keyboard that fine-tunes the next-word model on its messages."""

import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from dichtheitspruefung import record_update_mod
from nwp_demo.privacy import local_dp_mod
from nwp_demo.task import NextWordModel, TrainConfig, client_messages, evaluate, train

# Order matters: the first mod wraps all others, so the recorder sees the update
# after clipping and noise, i.e. exactly what leaves the device.
app = ClientApp(mods=[record_update_mod, local_dp_mod])


def _setup(msg: Message, context: Context) -> tuple[NextWordModel, list[str], int]:
    model = NextWordModel()
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    partition_id = int(context.node_config["partition-id"])
    messages = client_messages(partition_id, int(context.run_config["messages-per-client"]))
    return model, messages, partition_id


def _node_record(partition_id: int) -> ConfigRecord:
    """Probe run only: tells the audit which synthetic data set this node used."""
    return ConfigRecord({"partition-id": partition_id})


@app.train()
def train_fn(msg: Message, context: Context) -> Message:
    model, messages, partition_id = _setup(msg, context)
    cfg = TrainConfig(
        epochs=int(context.run_config["local-epochs"]),
        batch_size=int(context.run_config["batch-size"]),
        lr=float(context.run_config["learning-rate"]),
    )
    torch.manual_seed(partition_id)
    loss = train(model, messages, cfg, seed=partition_id)
    content = RecordDict({
        "arrays": ArrayRecord(model.state_dict()),
        "metrics": MetricRecord({"train_loss": loss, "num-examples": len(messages)}),
        "node": _node_record(partition_id),
    })
    return Message(content=content, reply_to=msg)


@app.evaluate()
def evaluate_fn(msg: Message, context: Context) -> Message:
    model, messages, partition_id = _setup(msg, context)
    content = RecordDict({
        "metrics": MetricRecord({"eval_loss": evaluate(model, messages),
                                 "num-examples": len(messages)}),
        "node": _node_record(partition_id),
    })
    return Message(content=content, reply_to=msg)
