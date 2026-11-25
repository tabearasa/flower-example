"""Local live dashboard for Dichtheitsprüfung probe runs and the live keyboard.

The ServerApp posts events to /api/events (see nwp_demo/reporting.py); the page
in index.html polls /api/runs and /api/runs/<id>/events and draws them.

The keyboard endpoints let you play one phone yourself: get next-word
suggestions from the latest global model, then "send" your messages as a local
update and see what an honest-but-curious server reconstructs from it.

Usage: python dashboard/server.py [--host 127.0.0.1] [--port 8050]
"""

import argparse
import json
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))  # nwp_demo and dichtheitspruefung live next to dashboard/
STORE = ROOT / ".flwr" / "dashboard" / "events.jsonl"
AUDIT_DIR = ROOT / ".flwr" / "audit"

app = FastAPI(title="Dichtheitsprüfung dashboard")
events: dict[int, list[dict]] = defaultdict(list)


def _load_store() -> None:
    if not STORE.exists():
        return
    for line in STORE.read_text().splitlines():
        event = json.loads(line)
        events[event["run_id"]].append(event)


@app.post("/api/events")
async def add_event(request: Request) -> dict:
    event = await request.json()
    event["time"] = time.time()
    events[int(event["run_id"])].append(event)
    STORE.parent.mkdir(parents=True, exist_ok=True)
    with STORE.open("a") as f:
        f.write(json.dumps(event) + "\n")
    return {"ok": True}


@app.get("/api/runs")
def list_runs() -> list[dict]:
    runs = []
    for run_id, run_events in events.items():
        kinds = {e["kind"] for e in run_events}
        runs.append(
            {
                "run_id": str(run_id),  # str: run ids exceed JS integer precision
                "started": run_events[0]["time"],
                "status": "finished" if "finish" in kinds else "running",
            }
        )
    return sorted(runs, key=lambda r: r["started"], reverse=True)


@app.get("/api/runs/{run_id}/events")
def run_events(run_id: int, since: int = 0) -> list[dict]:
    return [{**e, "run_id": str(e["run_id"])} for e in events.get(run_id, [])[since:]]


@app.delete("/api/runs/{run_id}")
def delete_run(run_id: int) -> dict:
    events.pop(run_id, None)
    if STORE.exists():
        kept = [line for line in STORE.read_text().splitlines()
                if json.loads(line)["run_id"] != run_id]
        STORE.write_text("".join(line + "\n" for line in kept))
    return {"ok": True}


# --- Live keyboard ------------------------------------------------------------------

class _Models:
    """The model the keyboard uses: the newest global model, else the pre-trained one."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pretrained = None
        self._cache: tuple[Path, float, dict, dict] | None = None  # path, mtime, arrays, info

    def current(self) -> tuple[dict, dict]:
        from nwp_demo import task

        files = sorted(AUDIT_DIR.glob("*/global.npz"), key=lambda p: p.stat().st_mtime)
        with self._lock:
            if files:
                path, mtime = files[-1], files[-1].stat().st_mtime
                if not self._cache or self._cache[:2] != (path, mtime):
                    with np.load(path) as data:
                        arrays = {k: data[k] for k in data.files if k != "__round__"}
                        rnd = int(data["__round__"])
                    info = {"source": "global", "run_id": path.parent.name, "round": rnd}
                    self._cache = (path, mtime, arrays, info)
                return self._cache[2], self._cache[3]
            if self._pretrained is None:
                self._pretrained = task.model_arrays(task.pretrained_model())
            return self._pretrained, {"source": "pretrained"}


MODELS = _Models()


@app.get("/api/keyboard/info")
def keyboard_info() -> dict:
    from nwp_demo import task

    _, model = MODELS.current()
    return {
        "model": model,
        "sentence_len": task.SENTENCE_LEN,
        "dictionary": [w for w in task.VOCAB if w not in (task.BOS, task.UNK)],
        "examples": task.client_messages(3, 8),
    }


@app.get("/api/keyboard/suggest")
def keyboard_suggest(text: str = "", prefix: str = "", k: int = 3) -> dict:
    """Top-k next words after the words in ``text``, optionally starting with ``prefix``."""
    import torch

    from nwp_demo import task

    arrays, model_info = MODELS.current()
    model = task.model_from_arrays(arrays)
    ids = [task.WORD_TO_ID[task.BOS]] + [
        task.WORD_TO_ID.get(w, task.WORD_TO_ID[task.UNK]) for w in text.lower().split()]
    with torch.no_grad():
        probs = torch.softmax(model(torch.tensor([ids]))[0, -1], dim=-1)
    probs[[task.WORD_TO_ID[task.BOS], task.WORD_TO_ID[task.UNK]]] = 0
    if prefix := prefix.lower().strip():
        probs[[i for i, w in enumerate(task.VOCAB) if not w.startswith(prefix)]] = 0
    k = min(k, int((probs > 0).sum()))
    top = torch.topk(probs, k)
    return {"model": model_info, "suggestions": [
        {"word": task.VOCAB[i], "p": round(float(p), 4)} for p, i in zip(top.values, top.indices)]}


class KeyboardUpdate(BaseModel):
    messages: list[str] = Field(min_length=1, max_length=64)
    epochs: int = Field(20, ge=1, le=200)
    batch_size: int = Field(8, ge=1, le=64)
    lr: float = Field(0.1, gt=0, le=2)
    clip: float = Field(0.0, ge=0)
    sigma: float = Field(0.0, ge=0)


@app.post("/api/keyboard/attack")
def keyboard_attack(body: KeyboardUpdate) -> dict:
    """Train like a phone on the typed messages, then attack the update it would send."""
    import torch

    from dichtheitspruefung.attacks import nwp_bias
    from dichtheitspruefung.records import UpdateRecord
    from nwp_demo import task
    from nwp_demo.privacy import clip_and_noise

    messages = [" ".join(m.lower().split()) for m in body.messages]
    bad = [m for m in messages if len(m.split()) != task.SENTENCE_LEN]
    if bad:
        raise HTTPException(422, f"Every message needs exactly {task.SENTENCE_LEN} words: {bad}")
    # What the model can see: words outside the dictionary become <UNK>.
    seen = [" ".join(w if w in task.WORD_TO_ID else task.UNK for w in m.split()) for m in messages]

    before, model_info = MODELS.current()
    model = task.model_from_arrays(before)
    torch.manual_seed(0)
    task.train(model, seen, task.TrainConfig(body.epochs, body.batch_size, body.lr))
    sent = clip_and_noise(before, task.model_arrays(model), body.clip, body.sigma)

    record = UpdateRecord("client", 0, 0, 0, before, sent, {"num-examples": len(seen)})
    target = task.audit_target()
    result = nwp_bias.reconstruct(record, target, noise_std=body.sigma)
    metrics = nwp_bias.score(result, seen, None)

    delta = record.delta[target.bias_key]
    typed = {w for m in seen for w in m.split()}
    order = np.argsort(-delta)
    top = [int(i) for i in order[:40] if i != target.bos_id]
    return {
        "model": model_info,
        "messages": messages,
        "seen": seen,
        "unknown_words": sorted({w for m in messages for w in m.split()} - set(task.WORD_TO_ID)),
        "recovered_words": result.words,
        "reconstructed": [
            {"typed": t, "recovered": max(result.sentences, default="",
                                          key=lambda r: nwp_bias.levenshtein_ratio(t, r)),
             "similarity": round(max((nwp_bias.levenshtein_ratio(t, r) for r in result.sentences),
                                     default=0.0), 1)}
            for t in seen
        ],
        "metrics": metrics,
        "threshold": 3.0 * body.sigma,
        "bias_change": [{"word": task.VOCAB[i], "delta": float(delta[i]),
                         "typed": task.VOCAB[i] in typed} for i in top],
    }


@app.get("/")
def index() -> FileResponse:
    return FileResponse(HERE / "index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    args = parser.parse_args()
    _load_store()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
