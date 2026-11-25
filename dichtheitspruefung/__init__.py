"""Dichtheitsprüfung: test how much Flower model updates leak about training data.

Two adapters capture what a federation really transmits during a probe run with
synthetic data, attack modules try to recover that data, and the report says how
much they got back:

* ``client_mod.record_update_mod``  ClientApp mod (client's view, after local DP)
* ``grid.AuditGrid``                Grid wrapper (server's view)
* ``attacks.nwp_bias``              text reconstruction from next-word updates
* ``report``                        JSON findings with metrics and explanations
"""

from dichtheitspruefung.client_mod import record_update_mod
from dichtheitspruefung.grid import AuditGrid
from dichtheitspruefung.records import UpdateRecord, load_records

__all__ = ["AuditGrid", "UpdateRecord", "load_records", "record_update_mod"]
