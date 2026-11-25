"""Text reconstruction from next-word-prediction updates (Suliman & Leith 2023).

Reference: M. Suliman, D. Leith, "Two Models are Better than One: Federated
Learning Is Not Private For Google GBoard Next Word Prediction", ESORICS 2023,
arXiv:2210.16947.

Threat model: honest-but-curious server. It sees the global model theta0 it sent
and the model theta1 a client sent back after local training (FedSGD or FedAvg
with several local epochs and mini-batches).

Step 1, which words were typed: for cross-entropy, the gradient of the output
bias is  sum_t (p_t,k - [k == target_t]).  It is negative only for words that
were targets, so local SGD *raises* their bias and lowers all others. The paper
writes the rule for the gradient direction (d_i < 0); on the parameter change
theta1 - theta0 it reads: typed words = { k : delta_bias_k > 0 }. With local DP
noise of known std sigma, a magnitude cutoff (delta_bias_k > c * sigma) removes
most false positives.

Step 2, in which order ("two models"): start every candidate with <S> and one
recovered word, then repeatedly append the word that the *updated* model theta1
predicts most strongly, restricted to the recovered words. Rank candidates by
how much more likely theta1 finds them than theta0:

    PP_theta(x)  = sum_i -log Pr(x_i | x_<i; theta)
    score(x)     = (PP_theta0(x) - PP_theta1(x)) / PP_theta0(x)

and keep as many sentences as the client reported examples.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from dichtheitspruefung.records import Arrays, UpdateRecord

NAME = "nwp-bias-reconstruction"
REFERENCE = "Suliman & Leith, ESORICS 2023, arXiv:2210.16947"
THREAT_MODEL = "honest-but-curious server"


@dataclass
class NWPTarget:
    """What the attack needs to know about the model under test."""

    vocab: list[str]
    bos_id: int
    bias_key: str  # name of the output-layer bias in the model's arrays
    sentence_len: int
    model_from_arrays: Callable[[Arrays], torch.nn.Module]


@dataclass
class Reconstruction:
    words: list[str]
    sentences: list[str]
    scores: list[float]


def recover_words(record: UpdateRecord, target: NWPTarget, noise_std: float = 0.0,
                  cutoff: float = 3.0) -> list[int]:
    """Step 1: indices whose output bias went up (above the noise floor)."""
    delta = record.delta[target.bias_key]
    threshold = cutoff * noise_std
    ids = np.flatnonzero(delta > threshold)
    return [int(i) for i in ids if i != target.bos_id]


@torch.no_grad()
def _log_perplexity(model: torch.nn.Module, tokens: list[int]) -> float:
    x = torch.tensor([tokens[:-1]])
    log_probs = torch.log_softmax(model(x)[0], dim=-1)
    return -log_probs[torch.arange(len(tokens) - 1), torch.tensor(tokens[1:])].sum().item()


@torch.no_grad()
def reconstruct(record: UpdateRecord, target: NWPTarget, noise_std: float = 0.0,
                cutoff: float = 3.0) -> Reconstruction:
    """Run both steps of the attack on one recorded update."""
    word_ids = recover_words(record, target, noise_std, cutoff)
    if not word_ids:
        return Reconstruction([], [], [])
    model0 = target.model_from_arrays(record.before)
    model1 = target.model_from_arrays(record.after)
    allowed = torch.full((len(target.vocab),), float("-inf"))
    allowed[word_ids] = 0.0

    candidates: dict[tuple[int, ...], float] = {}
    for first in word_ids:
        tokens = [target.bos_id, first]
        while len(tokens) <= target.sentence_len:
            logits = model1(torch.tensor([tokens]))[0, -1]
            tokens.append(int(torch.argmax(logits + allowed)))
        pp0 = _log_perplexity(model0, tokens)
        pp1 = _log_perplexity(model1, tokens)
        candidates[tuple(tokens[1:])] = (pp0 - pp1) / pp0

    ranked = sorted(candidates.items(), key=lambda kv: kv[1], reverse=True)
    n_sentences = int(record.meta.get("num-examples") or len(ranked))
    top = ranked[:n_sentences]
    return Reconstruction(
        words=[target.vocab[i] for i in word_ids],
        sentences=[" ".join(target.vocab[i] for i in s) for s, _ in top],
        scores=[round(score, 4) for _, score in top],
    )


# --- Scoring against the known probe data ----------------------------------------

def _levenshtein(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, wa in enumerate(a, 1):
        cur = [i]
        for j, wb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (wa != wb)))
        prev = cur
    return prev[-1]


def levenshtein_ratio(a: str, b: str) -> float:
    """Word-level similarity in [0, 100] (100 = identical), as in the paper."""
    wa, wb = a.split(), b.split()
    if not wa and not wb:
        return 100.0
    return 100.0 * (1 - _levenshtein(wa, wb) / max(len(wa), len(wb)))


def score(result: Reconstruction, sentences: list[str], canary: str | None) -> dict:
    """Precision/recall/F1 of the word set and sentence similarity to the truth."""
    truth = {w for s in sentences for w in s.split()}
    found = set(result.words)
    hits = len(truth & found)
    precision = hits / len(found) if found else 0.0
    recall = hits / len(truth) if truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if hits else 0.0
    best = [max((levenshtein_ratio(t, r) for r in result.sentences), default=0.0)
            for t in sentences]
    metrics = {
        "word_precision": round(precision, 3),
        "word_recall": round(recall, 3),
        "word_f1": round(f1, 3),
        "sentence_similarity": round(float(np.mean(best)), 1),
        "sentences_exact": round(sum(b == 100.0 for b in best) / len(sentences), 3),
    }
    if canary is not None:
        metrics["canary_words_recovered"] = round(
            len(set(canary.split()) & found) / len(canary.split()), 3)
        metrics["canary_sentence_recovered"] = canary in result.sentences
    return metrics
