# Dichtheitsprüfung

*Dichtheitsprüfung* (German for "leak test") checks how much a Flower
federation leaks about its training data: run it once with synthetic data
("probe run"), record the updates it
really transmits, attack them with a known privacy attack and report how much of
the training data comes back.

The demo attack is the Gboard next-word-prediction attack by Suliman & Leith,
["Two Models are Better than One"](https://arxiv.org/abs/2210.16947) (ESORICS 2023).
An honest-but-curious server rebuilds the text messages a phone typed from a
single model update:

1. **Which words:** training raises the output bias of every word the client
   typed and lowers all others. Typed words = bias went up (above `3·σ` when
   local DP noise σ is used).
2. **In which order:** start with each recovered word and greedily append the
   word the *updated* model predicts best, restricted to the recovered words.
   Rank by the drop in log-perplexity from the old to the new model.

The model is a scaled-down Gboard LSTM (tied embeddings + output bias, 142-word
dictionary). Each client holds 16 four-word text messages. Client 0 also holds a
canary, `my pin is 4711`, which appears nowhere else.

## Setup

```bash
uv sync
```

## Run

```bash
source .venv/bin/activate
./local-grid.sh dashboard          # live dashboard on http://127.0.0.1:8050
flwr run . --stream                # probe run (local simulation)
```

After each round the ServerApp attacks that round's updates and sends the result
to the dashboard. At the end it logs a summary and writes
`.flwr/audit/<run-id>/report.json`. Without the dashboard the run works the same.

Compare protections through the run config:

```bash
flwr run . --stream --run-config "local-dp-sigma=0.01 local-dp-clip=5.0"
```

| run config                                   | word F1 | sentence sim. | canary  |
|----------------------------------------------|--------:|--------------:|---------|
| defaults (20 local epochs, batch 8)          |    0.89 |            65 | leaked  |
| `local-dp-clip=1.0` (clipping only)          |    0.88 |            59 | leaked  |
| `local-dp-sigma=0.001`                       |    0.79 |            43 | leaked  |
| `local-dp-sigma=0.01 local-dp-clip=5.0`      |    0.27 |            15 | safe    |

Clipping alone does not help: it rescales the update but keeps the sign of the
bias change, and the sign is all step 1 needs.

## Dashboard

`dashboard/server.py` (FastAPI) stores the events the ServerApp posts in
`.flwr/dashboard/events.jsonl`. Tabs:

- **Leakage:** per round and client: words found, precision/recall/F1, messages
  rebuilt verbatim, canary, severity. Click a row to see typed vs. rebuilt messages.
- **Live keyboard:** be one phone yourself. Type four-word messages with
  next-word suggestions from the latest global model (or the pre-trained model
  before the first run), pick local noise, clipping and epochs, and send the
  update. The page shows what the server rebuilds and the output-bias change
  that gives the words away.
- **Scalars, Distributions, Topology, Runs, Events:** training and leakage
  metrics over rounds, spread across clients, the federation, run configs.

## How it plugs into Flower

Two adapters, no change to the training code or the strategy:

- **Client mod** `dichtheitspruefung.record_update_mod`: first entry in
  `ClientApp(mods=[record_update_mod, local_dp_mod])`, so it wraps every other
  mod and records the update *after* clipping and noise, i.e. what leaves the
  device (`.flwr/audit/<run-id>/client/`).
- **Grid wrapper** `dichtheitspruefung.AuditGrid`: wraps the `Grid` in
  `@app.main()` and pairs each sent global model with the node's reply, i.e. what
  an honest-but-curious server sees (`.flwr/audit/<run-id>/server/`).

Re-run the attack offline on either view, or print a stored report:

```bash
python -m dichtheitspruefung attack .flwr/audit/<run-id>/client --task nwp_demo.task
python -m dichtheitspruefung show   .flwr/audit/<run-id>/report.json
```

A task module provides `audit_target()` (how to build the model from arrays,
dictionary, name of the output bias) and `ground_truth(partition_id, n)` (the
known probe data, only used for scoring). The client tags its replies with its
`partition-id` so the audit can look up the probe data. That is fine in a probe
run with synthetic data and must not be done with real data.

## Local deployment (SuperLink + SuperNodes)

`./local-grid.sh start 5` starts one `flower-superlink` and 5 `flower-supernode`
processes plus the dashboard; `flwr run . local-deployment --stream` runs the
probe on them; `./local-grid.sh stop` stops everything. It needs this connection
in `~/.flwr/config.toml`:

```toml
[superlink.local-deployment]
address = "127.0.0.1:9093"
insecure = true
```

The SuperLink runs with `--insecure` and Flower's default API addresses, which
listen on all network interfaces, not only on localhost.

## Layout

```
├── pyproject.toml           # app metadata, components, run config
├── local-grid.sh            # dashboard / local SuperLink + SuperNodes
├── dichtheitspruefung/      # the audit library
│   ├── client_mod.py        # ClientApp mod: client-side recording
│   ├── grid.py              # AuditGrid: server-side recording
│   ├── records.py           # UpdateRecord (model before/after, .npz on disk)
│   ├── attacks/nwp_bias.py  # Suliman & Leith word + sentence reconstruction
│   ├── report.py            # metrics, severity, explanations, JSON report
│   └── __main__.py          # CLI: attack / show
├── nwp_demo/                # Gboard-style next-word prediction app
│   ├── task.py              # dictionary, synthetic messages + canary, LSTM
│   ├── privacy.py           # clipping + local Gaussian noise (defence under test)
│   ├── reporting.py         # per-round attack + dashboard events
│   ├── client_app.py
│   └── server_app.py        # FedAvg in an AuditGrid, writes the report
└── dashboard/               # live dashboard + live keyboard
```

Flower's own `LocalDpMod` works on the legacy FitIns/FitRes message format and
not on the Message API `arrays` used here, so `nwp_demo/privacy.py` implements
the same clip-and-noise step.
