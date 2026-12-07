"""Shared co-purchase counts, graph construction and artifact utilities."""
from pathlib import Path
import hashlib
import json
import math
import pickle
import time

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, triu

METRICS = ["CoCount", "Jaccard", "Lift"]
THRESHOLDS = [1, 2, 5, 10, 20]
SEEDS = list(range(20))
SAMPLE_SEEDS = list(range(42, 52))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as file:
        pickle.dump(obj, file, protocol=pickle.HIGHEST_PROTOCOL)
    temporary.replace(path)


def read(path):
    with Path(path).open("rb") as file:
        return pickle.load(file)


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def counts(baskets, ids, invoices):
    ii, gi = pd.Index(invoices), pd.Index(ids)
    rr, cc = ii.get_indexer(baskets.InvoiceNo), gi.get_indexer(baskets.ProductGroupID)
    assert (rr >= 0).all() and (cc >= 0).all()
    incidence = csr_matrix((np.ones(len(baskets), dtype=np.int64), (rr, cc)), shape=(len(ii), len(gi)))
    assert incidence.data.max() == 1
    freq = np.asarray(incidence.sum(axis=0)).ravel()
    matrix = incidence.T @ incidence
    upper = triu(matrix, k=1, format="coo")
    order = np.lexsort((upper.col, upper.row))
    a, b, co = upper.row[order], upper.col[order], upper.data[order]
    assert np.array_equal(matrix.diagonal(), freq)
    sizes = np.asarray(incidence.sum(axis=1)).ravel()
    assert int(co.sum()) == sum(math.comb(int(k), 2) for k in sizes)
    assert (co > 0).all() and (co <= np.minimum(freq[a], freq[b])).all()
    return {"a": a, "b": b, "co": co, "freq": freq, "N": len(ii), "pair_occurrences": int(co.sum())}


def config_id(t, weight):
    return f"T{t:02d}_{weight}"


def make_graph(c, t, weight, ctx):
    mask = c["co"] >= t
    a, b, co = c["a"][mask], c["b"][mask], c["co"][mask].astype(float)
    fa, fb = c["freq"][a].astype(float), c["freq"][b].astype(float)
    if weight == "CoCount":
        weights = co
    elif weight == "Jaccard":
        weights = co / (fa + fb - co)
        assert ((weights > 0) & (weights <= 1)).all()
    elif weight == "Lift":
        weights = co * c["N"] / (fa * fb)
        assert np.allclose(weights, (co / c["N"]) / ((fa / c["N"]) * (fb / c["N"])))
    else:
        raise ValueError(weight)
    assert np.isfinite(weights).all() and (weights > 0).all()
    g = nx.Graph()
    g.add_nodes_from(ctx["ids"])
    g.add_weighted_edges_from((ctx["ids"][i], ctx["ids"][j], float(w)) for i, j, w in zip(a, b, weights))
    assert g.number_of_nodes() == len(ctx["ids"]) and g.number_of_edges() == int(mask.sum())
    assert nx.number_of_selfloops(g) == 0
    # The edge mask is weight-independent; retain all original nodes.
    g.graph.update(Config=config_id(t, weight), Threshold=t, Weight=weight, Invoices=c["N"])
    return g


def graph_hash(g):
    h = hashlib.sha256()
    for node in g:
        h.update((node + "\n").encode())
    for a, b, d in g.edges(data=True):
        h.update((a + "\t" + b + "\t" + float(d["weight"]).hex() + "\n").encode())
    return h.hexdigest()


def graph_metrics(g):
    active = sum(degree > 0 for _, degree in g.degree())
    return {"Config": g.graph["Config"], "Threshold": g.graph["Threshold"], "Weight": g.graph["Weight"],
            "Nodes": len(g), "Edges": g.number_of_edges(), "ActiveNodes": active, "ActiveCoverage": active / len(g),
            "Isolates": len(g) - active, "Components": nx.number_connected_components(g), "GraphSHA256": graph_hash(g)}


def canonical(partition):
    return sorted((set(c) for c in partition), key=lambda c: (-len(c), min(c)))


def algorithm(g, name, seed=None):
    started = time.perf_counter()
    if g.number_of_edges() == 0:
        p = [{node} for node in g]
    elif name == "Greedy":
        p = nx.community.greedy_modularity_communities(g, weight="weight", resolution=1, cutoff=1)
    else:
        p = nx.community.louvain_communities(g, weight="weight", resolution=1, seed=int(seed), threshold=1e-7)
    return canonical(p), time.perf_counter() - started
