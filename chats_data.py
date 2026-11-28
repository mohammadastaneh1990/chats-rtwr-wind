"""Read one kind of observation from the CHATS analysis table."""
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "chats_rtwr.parquet"
OUTPUT = ROOT / "output"


def read_records(kind, columns=None):
    fields = json.loads(pq.read_schema(DATA).metadata[b"record_columns"])
    if columns is None:
        columns = [name for name in fields[kind] if name != "record_type"]
    return pd.read_parquet(DATA, columns=columns, filters=[("record_type", "==", kind)])


def save_figure(fig, number):
    import matplotlib.pyplot as plt
    OUTPUT.mkdir(exist_ok=True)
    fig.savefig(OUTPUT / f"Figure_{number:02}.pdf", bbox_inches="tight")
    fig.savefig(OUTPUT / f"Figure_{number:02}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
