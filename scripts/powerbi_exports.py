"""Rebuild CSV inputs used by the Power BI data-quality pages."""
from pathlib import Path

import numpy as np
import pandas as pd

from network_utils import counts


def export_profiles(raw, cleaned, audit, non_product_codes, root):
    folder = Path(root) / "data/powerbi_diagnostics"
    folder.mkdir(parents=True, exist_ok=True)

    def write(name, frame):
        frame.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig")

    def profile(name, values):
        frame = pd.DataFrame(values, columns=["Category", "Value"])
        frame["Sort"] = np.arange(1, len(frame) + 1)
        write(name, frame)

    missing = raw.isna().sum()
    for column in raw.select_dtypes(include=["object", "string"]).columns:
        missing[column] += raw[column].astype("string").str.strip().eq("").sum()
    profile("DQ_Missing_Profile", list(missing.items()))
    cancelled = raw.InvoiceNo.str.upper().str.startswith("C", na=False)
    profile("DQ_Cancellation_Profile", [
        ("Cancelled rows", int(cancelled.sum())),
        ("Cancelled invoices", raw.loc[cancelled, "InvoiceNo"].nunique()),
        ("Non-cancelled rows", int((~cancelled).sum())),
    ])
    repeated = raw.groupby(["InvoiceNo", "StockCode"]).size()
    profile("DQ_Duplicate_Profile", [
        ("Exact duplicate excess rows", int(raw.duplicated().sum())),
        ("Repeated invoice-product groups", int(repeated.gt(1).sum())),
        ("Rows in repeated groups", int(repeated[repeated.gt(1)].sum())),
    ])
    for column, name in [("Quantity", "DQ_Quantity_Profile"), ("UnitPrice", "DQ_Price_Profile")]:
        labels = ["Negative", "Zero", "Above 0 to 1", "Above 1 to 5", "Above 5 to 10", "Above 10 to 100", "Above 100"]
        bins = pd.cut(raw[column], [-np.inf, -np.finfo(float).eps, 0, 1, 5, 10, 100, np.inf], labels=labels)
        values = bins.value_counts(sort=False)
        assert int(values.sum()) == raw[column].notna().sum()
        profile(name, list(values.items()))
    descriptions = raw.Description.astype("string").str.strip().replace("", pd.NA)
    variants = raw.assign(Description=descriptions).groupby("StockCode").Description.nunique()
    profile("DQ_Stock_Profile", [
        ("Distinct StockCodes", raw.StockCode.nunique()),
        ("StockCodes with multiple nonblank descriptions", int(variants.gt(1).sum())),
        ("Special service or accounting code rows", int(raw.StockCode.str.upper().isin(non_product_codes).sum())),
    ])
    months = raw.assign(Category=pd.to_datetime(raw.InvoiceDate).dt.to_period("M").astype(str))
    monthly = months.groupby("Category").agg(Value=("InvoiceNo", "nunique"), Lines=("InvoiceNo", "size")).reset_index()
    monthly["Sort"] = np.arange(1, len(monthly) + 1)
    write("DQ_Monthly_Profile", monthly)

    baskets = cleaned[["InvoiceNo", "StockCode"]].drop_duplicates()
    sizes = baskets.groupby("InvoiceNo").StockCode.nunique()
    categories = pd.cut(sizes, [0, 1, 5, 10, 20, 50, 100, np.inf],
                        labels=["1", "2-5", "6-10", "11-20", "21-50", "51-100", "Above 100"])
    profile("DQ_Basket_Distribution", list(categories.value_counts(sort=False).items()))
    profile("DQ_Basket_KPIs", [("Số giỏ hợp lệ", len(sizes)), ("SP phân biệt TB/giỏ", sizes.mean())])
    extreme = cleaned.assign(Revenue=cleaned.Quantity * cleaned.UnitPrice).groupby("InvoiceNo").agg(
        Value=("StockCode", "nunique"), Lines=("StockCode", "size"), Units=("Quantity", "sum"), Revenue=("Revenue", "sum"))
    extreme = extreme.rename_axis("Category").reset_index().sort_values(["Value", "Category"], ascending=[False, True]).head(20)
    extreme["Sort"] = np.arange(1, len(extreme) + 1)
    write("DQ_Extreme_Baskets", extreme)

    ids = sorted(baskets.StockCode.unique())
    frequency = counts(baskets.rename(columns={"StockCode": "ProductGroupID"}), ids, sizes.index)
    selected = np.argsort(-frequency["co"], kind="stable")[:20]
    a, b, co = frequency["a"][selected], frequency["b"][selected], frequency["co"][selected]
    fa, fb = frequency["freq"][a], frequency["freq"][b]
    pairs = pd.DataFrame({
        "Category": [f"{ids[i]} + {ids[j]}" for i, j in zip(a, b)], "Value": co,
        "Support": co / frequency["N"], "Lift": co * frequency["N"] / (fa * fb),
        "ConfidenceAB": co / fa, "ConfidenceBA": co / fb, "Sort": np.arange(1, len(co) + 1),
    })
    write("DQ_Candidate_Pairs", pairs)
    write("preprocessing_audit", pd.DataFrame(audit))
    print(f"Power BI diagnostics: rebuilt 12 CSV inputs in {folder}")
