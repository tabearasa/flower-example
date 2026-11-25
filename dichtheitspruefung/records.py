"""One observed model update: the model a client received and what it sent back."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from flwr.app import ArrayRecord, Message

Arrays = dict[str, np.ndarray]


def round_of(msg: Message) -> int:
    """Server round of a message: FedAvg puts it in config["server-round"]."""
    for config in msg.content.config_records.values():
        if "server-round" in config:
            return int(config["server-round"])
    return int(msg.metadata.group_id or 0)


def arrays_of(record: ArrayRecord) -> Arrays:
    """Copy an ArrayRecord into plain NumPy arrays, keeping the parameter names."""
    return {name: array.numpy().copy() for name, array in record.items()}


@dataclass
class UpdateRecord:
    """A single client update as seen at one observation point.

    ``before`` is the global model the server sent, ``after`` the model the client
    returned. ``observer`` is where it was captured: "client" (ClientApp mod, after
    local training, clipping and local DP noise) or "server" (Grid wrapper, exactly
    what arrives at the ServerApp).
    """

    observer: str
    run_id: int
    round: int
    node_id: int
    before: Arrays
    after: Arrays
    meta: dict = field(default_factory=dict)

    @property
    def delta(self) -> Arrays:
        return {k: self.after[k] - self.before[k] for k in self.after}

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"round{self.round:03d}_node{self.node_id}.npz"
        header = {k: getattr(self, k) for k in ("observer", "run_id", "round", "node_id")}
        np.savez_compressed(
            path,
            header=json.dumps({**header, "meta": self.meta}),
            **{f"before.{k}": v for k, v in self.before.items()},
            **{f"after.{k}": v for k, v in self.after.items()},
        )
        return path

    @classmethod
    def load(cls, path: Path) -> "UpdateRecord":
        with np.load(path) as data:
            header = json.loads(str(data["header"]))
            before = {k[7:]: data[k] for k in data.files if k.startswith("before.")}
            after = {k[6:]: data[k] for k in data.files if k.startswith("after.")}
        return cls(before=before, after=after, **header)


def load_records(directory: Path) -> list[UpdateRecord]:
    return [UpdateRecord.load(p) for p in sorted(Path(directory).glob("*.npz"))]
