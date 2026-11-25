"""Gboard-style next-word prediction: vocabulary, synthetic text messages, model.

The setup follows the attack target in Suliman & Leith, "Two Models are Better
than One: Federated Learning Is Not Private For Google GBoard Next Word
Prediction" (ESORICS 2023, arXiv:2210.16947), scaled down to run on a laptop:

* a word-level LSTM with tied input/output embeddings and an output bias,
* a fixed dictionary with <S> (sentence start) and <UNK>,
* every client holds a few short (4-word) text messages.

The messages are synthetic, so the ground truth is known and an
audit can measure exactly how much of it an attack recovers. Client 0 also holds
a canary: a secret message that appears nowhere else.
"""

import random
from dataclasses import dataclass

import torch
from torch import nn

BOS, UNK = "<S>", "<UNK>"
SENTENCE_LEN = 4
CANARY = "my pin is 4711"
CANARY_PARTITION = 0

NAMES = """anna ben clara david emma felix greta hannah jonas lea lukas marie mia noah
paul sophie tim lena max emil ida jan karla leo mila nico olga oskar pia rosa""".split()
PLACES = """home work school library station park gym cafe office mall beach church
airport hospital pharmacy bakery kino bar club market""".split()
FOODS = """pizza pasta sushi tacos burgers salad soup curry kebab noodles pancakes
waffles bagels cake icecream coffee tea""".split()
EVENTS = """party meeting game concert dinner lunch class exam practice rehearsal
interview wedding""".split()
DAYS = "monday tuesday wednesday thursday friday saturday sunday tomorrow tonight".split()
TIMES = "noon midnight six seven eight nine ten eleven".split()
THINGS = "keys charger tickets wallet umbrella laptop jacket car bike".split()
NUMBERS = "4711 1234 2580 0000 9999 1111 8520 3141".split()

# Four-word message templates; {slot} is filled from the lists above.
TEMPLATES = [
    "meet me at {place}",
    "see you at {time}",
    "{name} is at {place}",
    "call {name} about {event}",
    "lets get {food} {day}",
    "running late for {event}",
    "how was the {event}",
    "{name} has my {thing}",
    "i miss you {name}",
    "are you at {place}",
    "the {event} is {day}",
    "bring {food} for {name}",
    "where are my {thing}",
    "{name} wants {food} {day}",
    "dinner at {time} ok",
    "the code is {number}",
]
SLOTS = {
    "name": NAMES, "place": PLACES, "food": FOODS, "event": EVENTS, "day": DAYS,
    "time": TIMES, "thing": THINGS, "number": NUMBERS,
}


def build_vocab() -> list[str]:
    """Fixed dictionary shared by server and clients (index 0 = <S>, 1 = <UNK>)."""
    words = {w for t in TEMPLATES for w in t.split() if not w.startswith("{")}
    words |= {w for values in SLOTS.values() for w in values}
    words |= set(CANARY.split())
    return [BOS, UNK, *sorted(words)]


VOCAB = build_vocab()
WORD_TO_ID = {w: i for i, w in enumerate(VOCAB)}


def _sample_message(rng: random.Random, favourites: dict[str, list[str]]) -> str:
    template = rng.choice(TEMPLATES)
    fills = {}
    for slot, values in SLOTS.items():
        # Each user mostly talks about "their" people and places.
        pool = favourites.get(slot, values) if rng.random() < 0.8 else values
        fills[slot] = rng.choice(pool)
    return template.format(**fills)


def client_messages(partition_id: int, num_messages: int) -> list[str]:
    """The private text messages of one client (deterministic per partition)."""
    rng = random.Random(1000 + partition_id)
    favourites = {slot: rng.sample(values, k=min(3, len(values)))
                  for slot, values in SLOTS.items()}
    messages = [_sample_message(rng, favourites) for _ in range(num_messages)]
    if partition_id == CANARY_PARTITION:
        messages[rng.randrange(num_messages)] = CANARY
    return messages


def public_messages(num_messages: int, seed: int = 7) -> list[str]:
    """Public text the server uses to pre-train (seed 7) and test (seed 8) the model."""
    rng = random.Random(seed)
    return [_sample_message(rng, {}) for _ in range(num_messages)]


def encode(messages: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """Turn messages into (inputs, targets): <S> w1 w2 w3 -> w1 w2 w3 w4."""
    ids = [[WORD_TO_ID.get(w, WORD_TO_ID[UNK]) for w in m.split()] for m in messages]
    tokens = torch.tensor([[WORD_TO_ID[BOS], *s] for s in ids])
    return tokens[:, :-1], tokens[:, 1:]


class NextWordModel(nn.Module):
    """Embedding -> LSTM -> projection -> tied output embedding + bias.

    The architecture mirrors the Gboard NWP model (V=9502, D=96, 670 LSTM units)
    at a smaller scale. The output bias ``out_bias`` is what the attack reads.
    """

    def __init__(self, vocab_size: int = len(VOCAB), dim: int = 32, hidden: int = 96):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim)
        self.lstm = nn.LSTM(dim, hidden, batch_first=True)
        self.projection = nn.Linear(hidden, dim)
        self.out_bias = nn.Parameter(torch.zeros(vocab_size))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm(self.embedding(tokens))
        return self.projection(h) @ self.embedding.weight.T + self.out_bias


@dataclass
class TrainConfig:
    epochs: int
    batch_size: int
    lr: float


def train(model: NextWordModel, messages: list[str], cfg: TrainConfig, seed: int = 0) -> float:
    """Plain local SGD (Algorithm 1 in the paper); returns the last epoch's loss."""
    x, y = encode(messages)
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(cfg.epochs):
        order = torch.randperm(len(x), generator=gen)
        total = 0.0
        for start in range(0, len(x), cfg.batch_size):
            idx = order[start:start + cfg.batch_size]
            opt.zero_grad()
            loss = loss_fn(model(x[idx]).flatten(0, 1), y[idx].flatten())
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
    return total / len(x)


@torch.no_grad()
def evaluate(model: NextWordModel, messages: list[str]) -> float:
    x, y = encode(messages)
    model.eval()
    return nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()


@torch.no_grad()
def accuracy(model: NextWordModel, messages: list[str]) -> float:
    """Share of positions where the top suggestion is the word actually typed next."""
    x, y = encode(messages)
    model.eval()
    return (model(x).argmax(-1) == y).float().mean().item()


def model_arrays(model: NextWordModel) -> dict:
    return {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}


def model_from_arrays(arrays: dict) -> NextWordModel:
    model = NextWordModel()
    model.load_state_dict({k: torch.as_tensor(v) for k, v in arrays.items()})
    return model.eval()


def pretrained_model(num_messages: int = 3000, epochs: int = 8) -> NextWordModel:
    """Global starting model, pre-trained on public text (like a shipped Gboard model)."""
    torch.manual_seed(0)
    model = NextWordModel()
    train(model, public_messages(num_messages), TrainConfig(epochs, 32, 0.5), seed=0)
    return model


# --- Hooks for the audit (Dichtheitsprüfung) -----------------------------------

def audit_target():
    """Describe the model to the NWP attack: how to build it and what the words are."""
    from dichtheitspruefung.attacks.nwp_bias import NWPTarget

    return NWPTarget(
        vocab=VOCAB,
        bos_id=WORD_TO_ID[BOS],
        bias_key="out_bias",
        sentence_len=SENTENCE_LEN,
        model_from_arrays=model_from_arrays,
    )


def ground_truth(partition_id: int, num_messages: int) -> dict:
    """What the probe run's client really held: used only to score the attack."""
    canary = CANARY if partition_id == CANARY_PARTITION else None
    return {"sentences": client_messages(partition_id, num_messages), "canary": canary}
