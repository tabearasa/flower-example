"""Client-side protection under test: update clipping plus local Gaussian noise.

This is "single noise addition" (Algorithm 4 in Suliman & Leith): train without
noise, clip the update to L2 norm ``local-dp-clip``, add N(0, local-dp-sigma) to
every parameter. Flower's own ``LocalDpMod`` does the same for the legacy
FitIns/FitRes message format; this mod works on the Message API ("arrays").
Both values come from the run config; 0 switches the step off.
"""

import numpy as np
from flwr.app import Array, ArrayRecord, Context, Message, MessageType
from flwr.clientapp.typing import ClientAppCallable

Arrays = dict[str, np.ndarray]


def clip_and_noise(before: Arrays, after: Arrays, clip: float, sigma: float,
                   rng: np.random.Generator | None = None) -> Arrays:
    """Return the model to send: before + clipped update + N(0, sigma) noise."""
    rng = rng or np.random.default_rng()
    delta = {k: after[k] - before[k] for k in after}
    if clip:
        norm = np.sqrt(sum(float(np.sum(d**2)) for d in delta.values()))
        delta = {k: d * min(1.0, clip / (norm + 1e-12)) for k, d in delta.items()}
    return {
        k: (before[k] + d + (rng.normal(0.0, sigma, size=d.shape) if sigma else 0)).astype(before[k].dtype)
        for k, d in delta.items()
    }


def local_dp_mod(msg: Message, context: Context, call_next: ClientAppCallable) -> Message:
    reply = call_next(msg, context)
    clip = float(context.run_config.get("local-dp-clip", 0.0))
    sigma = float(context.run_config.get("local-dp-sigma", 0.0))
    if msg.metadata.message_type != MessageType.TRAIN or reply.has_error() or not (clip or sigma):
        return reply

    before = {k: a.numpy() for k, a in msg.content["arrays"].items()}
    after = {k: a.numpy() for k, a in reply.content["arrays"].items()}
    sent = clip_and_noise(before, after, clip, sigma)
    reply.content["arrays"] = ArrayRecord({k: Array(v) for k, v in sent.items()})
    return reply
