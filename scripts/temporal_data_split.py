"""Invoice-level chronological train/validation/test split, produced by notebook 03."""
from pathlib import Path
import hashlib
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/data_grp_mau.csv"
SPLIT = ROOT / "data/processed/rq3_temporal_split.csv"
MANIFEST = ROOT / "data/processed/rq3_temporal_split.json"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_temporal_split(transactions=None):
    if transactions is None:
        transactions = pd.read_csv(SOURCE, usecols=["InvoiceNo", "InvoiceDate"], dtype={"InvoiceNo":str})
    data = transactions[["InvoiceNo", "InvoiceDate"]].copy()
    data.InvoiceNo = data.InvoiceNo.astype(str)
    data.InvoiceDate = pd.to_datetime(data.InvoiceDate, errors="raise")
    assert data.InvoiceDate.notna().all()
    invoices = data.groupby("InvoiceNo").InvoiceDate.agg(InvoiceStart="min", InvoiceDate="max").reset_index()
    invoices = invoices.sort_values(["InvoiceDate", "InvoiceNo"]).reset_index(drop=True)
    validation_start = invoices.iloc[int(len(invoices)*0.6)].InvoiceDate
    test_start = invoices.iloc[int(len(invoices)*0.8)].InvoiceDate
    invoices["Split"] = "test"
    invoices.loc[invoices.InvoiceDate < test_start, "Split"] = "validation"
    invoices.loc[invoices.InvoiceDate < validation_start, "Split"] = "train"
    assert invoices.InvoiceNo.is_unique and len(invoices) == data.InvoiceNo.nunique()
    groups = {s:invoices[invoices.Split.eq(s)] for s in ["train","validation","test"]}
    assert groups["train"].InvoiceDate.max() < groups["validation"].InvoiceDate.min()
    assert groups["validation"].InvoiceDate.max() < groups["test"].InvoiceDate.min()
    SPLIT.parent.mkdir(parents=True, exist_ok=True)
    invoices.to_csv(SPLIT,index=False,encoding="utf-8-sig")
    mapping = ROOT / "data/mapping/product_group_map.csv"
    manifest = {"producer":"03_louvain_data_preparation.ipynb", "revision":"chronological_60_20_20_v1",
                "source_file":str(SOURCE.relative_to(ROOT)), "source_sha256":sha(SOURCE),
                "mapping_sha256":sha(mapping), "split_sha256":sha(SPLIT),
                "validation_start":str(validation_start), "test_start":str(test_start),
                "invoice_date_rule":"latest line timestamp; equal timestamps stay together",
                "multi_timestamp_invoices":int(invoices.InvoiceStart.ne(invoices.InvoiceDate).sum()),
                "counts":{s:len(g) for s,g in groups.items()}, "validation":"PASS",
                "scope":"The full-data bundle is descriptive only. RQ2 fits train, selects on validation and refits train+validation; RQ3 evaluates test.",
                "taxonomy":"Frozen description-based manual mapping from notebook 02; historical availability is not independently established."}
    MANIFEST.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print("Chronological split saved by notebook 03:",manifest["counts"])
    print(f"Validation starts: {validation_start}; test starts: {test_start}")
    return invoices, manifest


if __name__ == "__main__":
    build_temporal_split()
