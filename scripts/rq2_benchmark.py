"""Historical full-data RQ2 benchmark. Active temporal workflow: community_pipeline.py.

python scripts/rq2_benchmark.py --stage all --workers 4
Stages: prepare, greedy, louvain, report, all. Results are checkpointed per graph.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import importlib.metadata
import json
import math
import os
from pathlib import Path
import pickle
import platform
import sys
import subprocess
import time
import traceback

import networkx as nx
import numpy as np
import pandas as pd
import scipy
from scipy.sparse import csr_matrix, triu
import sklearn
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/rq2_benchmark"
METRICS = ["CoCount", "Jaccard", "Lift"]
THRESHOLDS = [1, 2, 5, 10, 20]
SEEDS = list(range(20))
SAMPLE_SEEDS = list(range(42, 52))
PROTOCOL = {
    "revision": "rq2_threshold_v1", "thresholds": THRESHOLDS, "weights": METRICS,
    "gamma": 1.0, "algorithm_seeds": SEEDS, "sample_seeds": SAMPLE_SEEDS,
    "sample_fraction": 0.8, "ari_universe": "all_original_nodes",
    "additional_ari_universe": "fixed_full_configuration_active_nodes",
    "louvain_representative": "highest mean pairwise all-node ARI, then smallest seed",
    "subsample_louvain_seed": "full-data medoid seed, held fixed within configuration",
    "nondegenerate": "positive graph weight; each reference has more than one active community and fewer active communities than active nodes",
    "selection": "max min(GreedyDataARI,LouvainDataARI,LouvainSeedARI); coverage descending; min representative Q descending; T ascending; weight order CoCount,Jaccard,Lift",
    "large_basket_cutoff": 100,
}
CTX = None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dirs():
    (ROOT / "outputs/rq2").mkdir(parents=True, exist_ok=True)
    for name in ["tables", "partitions", "logs", "logs/counts"]:
        (OUT / name).mkdir(parents=True, exist_ok=True)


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


def table(name, rows):
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(OUT / "tables" / f"{name}.csv", index=False, encoding="utf-8-sig")
    return df


def context():
    global CTX
    if CTX is None:
        CTX = read(OUT / "logs/context.pkl")
    return CTX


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


def prepare():
    dirs()
    bundle_path = ROOT / "data/processed/louvain_preparation.pkl"
    existing = OUT / "logs/context.pkl"
    validation_path = OUT / "logs/input_validation.json"
    if existing.exists() and validation_path.exists():
        old = read(existing)
        if "large_removed" in old and (OUT / "logs/software_versions.json").exists():
            source_name = json.loads(validation_path.read_text(encoding="utf-8"))["source"]
            current_source_hash, current_bundle_hash = sha(ROOT / source_name), sha(bundle_path)
            signature = hashlib.sha256(json.dumps({"protocol": PROTOCOL, "source": current_source_hash,
                "bundle": current_bundle_hash}, sort_keys=True).encode()).hexdigest()
            if signature != old["signature"]:
                raise RuntimeError("Output directory contains a different protocol/source; archive it before starting a new benchmark.")
            for name, digest in old["protected"].items():
                actual = current_source_hash if Path(name) == Path(source_name) else sha(ROOT / name)
                assert actual == digest, f"Protected file changed: {name}"
            print("Prepared inputs already verified; matching checkpoints may be reused.", flush=True)
            return old
    bundle = read(bundle_path)
    source = ROOT / bundle["source_file"]
    assert sha(source) == bundle["source_sha256"]
    assert bundle["validation"].Result.eq("PASS").all()
    baskets = bundle["basket_df"].copy()
    assert not baskets.duplicated().any()
    ids = sorted(bundle["product_frequency"].ProductGroupID.tolist())
    invoices = np.array(sorted(baskets.InvoiceNo.unique()))
    assert len(invoices) == 19773 and len(ids) == 594, "Unexpected dataset counts; inspect before running."
    raw = pd.read_csv(source, dtype={"InvoiceNo": "string", "StockCode": "string", "ProductGroupID": "string"})
    expected = raw[["InvoiceNo", "ProductGroupID"]].drop_duplicates().sort_values(["InvoiceNo", "ProductGroupID"]).reset_index(drop=True)
    actual = baskets.sort_values(["InvoiceNo", "ProductGroupID"]).reset_index(drop=True)
    assert expected.astype(str).equals(actual.astype(str))
    protected = [source, ROOT / "data/processed/online_retail_preprocessed.csv", ROOT / "data/mapping/product_group_map.csv"]
    protected += sorted(ROOT.glob("0[1-4]*.ipynb"))
    for folder in [ROOT / "research_outputs/greedy_tuning", ROOT / "research_outputs/louvain_tuning"]:
        if folder.exists():
            protected += [p for p in folder.rglob("*") if p.is_file()]
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in protected}
    signature = hashlib.sha256(json.dumps({"protocol": PROTOCOL, "source": sha(source), "bundle": sha(bundle_path)}, sort_keys=True).encode()).hexdigest()
    if existing.exists():
        old = read(existing)
        if old["signature"] != signature:
            raise RuntimeError("Output directory contains a different protocol/source; archive it before starting a new benchmark.")
        assert all(sha(ROOT / name) == digest for name, digest in old["protected"].items())
        if "large_removed" in old and (OUT / "logs/software_versions.json").exists():
            print("Prepared inputs already verified; matching checkpoints may be reused.", flush=True)
            return old
    lookup = dict(zip(bundle["product_frequency"].ProductGroupID, bundle["product_frequency"].ProductGroup))
    ctx = {"signature": signature, "ids": ids, "lookup": lookup, "protected": hashes,
           "source_sha256": sha(source), "bundle_sha256": sha(bundle_path), "invoices": invoices.tolist(), "rows": len(raw)}
    dump(existing, ctx)
    full = counts(baskets, ids, invoices)
    dump(OUT / "logs/counts/full.pkl", full)
    # Independently verify each original weight against notebook 03.
    edge = bundle["edge_list"].set_index(["ProductGroupID_A", "ProductGroupID_B"])
    pairs = pd.MultiIndex.from_arrays([np.asarray(ids)[full["a"]], np.asarray(ids)[full["b"]]],
                                      names=["ProductGroupID_A", "ProductGroupID_B"])
    co = full["co"].astype(float)
    fa, fb = full["freq"][full["a"]], full["freq"][full["b"]]
    expected_weights = {"CoCount": co, "Jaccard": co / (fa + fb - co),
                        "Lift": co * full["N"] / (fa.astype(float) * fb)}
    assert len(edge) == len(pairs)
    for weight in METRICS:
        assert np.allclose(expected_weights[weight], edge[weight].reindex(pairs).to_numpy())
    sample_ids = {}
    n = int(np.floor(0.8 * len(invoices)))
    for seed in SAMPLE_SEEDS:
        selected = np.sort(np.random.default_rng(seed).choice(invoices, size=n, replace=False))
        assert len(selected) == len(set(selected)) == n
        sample_ids[str(seed)] = selected.tolist()
        dump(OUT / f"logs/counts/sample_{seed}.pkl", counts(baskets.loc[baskets.InvoiceNo.isin(selected)], ids, selected))
    sizes = baskets.groupby("InvoiceNo").size()
    large_ids = sizes.index[sizes.gt(100)]
    kept = invoices[~np.isin(invoices, large_ids)]
    filtered = counts(baskets.loc[~baskets.InvoiceNo.isin(large_ids)], ids, kept)
    dump(OUT / "logs/counts/without_large.pkl", filtered)
    ctx.update(large_removed=len(large_ids), large_removed_share=len(large_ids) / len(invoices),
               large_pair_occurrences=full["pair_occurrences"] - filtered["pair_occurrences"],
               full_pair_occurrences=full["pair_occurrences"])
    dump(existing, ctx)
    write_json(OUT / "logs/invoice_subsamples.json", sample_ids)
    write_json(OUT / "logs/protocol.json", PROTOCOL)
    versions = {"python": platform.python_version(), "networkx": nx.__version__, "numpy": np.__version__,
                "pandas": pd.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__}
    write_json(OUT / "logs/software_versions.json", versions)
    write_json(OUT / "logs/input_validation.json", {"status": "PASS", "invoices": len(invoices), "product_types": len(ids),
        "transaction_rows": len(raw), "invoice_group_rows": len(baskets), "source": str(source.relative_to(ROOT)),
        "mapping": "data/mapping/product_group_map.csv", "protected_sha256": hashes,
        "discrepancies": [], "baseline_reuse": "Only matching T=1, gamma=1 full-data runs; each reused Q is recomputed."})
    print(f"Verified {len(invoices):,} invoices, {len(ids)} types; 10 shared samples of {n:,} invoices.", flush=True)
    return ctx


def config_id(t, weight):
    return f"T{t:02d}_{weight}"


def make_graph(c, t, weight, ctx=None):
    ctx = ctx or context()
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


def vector(partition, ids):
    assignments = {node: i for i, community in enumerate(partition) for node in community}
    assert len(assignments) == sum(map(len, partition)) == len(context()["ids"])
    assert set(assignments) == set(context()["ids"])
    return np.array([assignments[node] for node in ids], dtype=int)


def partition_metrics(g, p):
    vector(p, context()["ids"])
    active = {n for n, degree in g.degree() if degree > 0}
    sizes = [len(c) for c in p]
    active_sizes = [len(c & active) for c in p]
    singleton = sum(s == 1 for s in sizes)
    active_singletons = sum(len(c) == 1 and next(iter(c)) in active for c in p)
    active_communities = sum(s > 0 for s in active_sizes)
    q = nx.community.modularity(g, p, weight="weight", resolution=1) if g.size(weight="weight") > 0 else np.nan
    return {"Modularity": q, "Communities": len(p), "LargestCommunitySize": max(sizes, default=0),
        "LargestCommunityShare": max(sizes, default=0) / len(g),
        "LargestActiveCommunityShare": max(active_sizes, default=0) / len(active) if active else np.nan,
        "SingletonCount": singleton, "SingletonShare": singleton / len(g),
        "ActiveSingletonCount": active_singletons,
        "ActiveSingletonShare": active_singletons / len(active) if active else np.nan,
        "ActiveCommunities": active_communities,
        "Nondegenerate": g.size(weight="weight") > 0 and 1 < active_communities < len(active)}


def algorithm(g, name, seed=None):
    started = time.perf_counter()
    if g.number_of_edges() == 0:
        p = [{node} for node in g]
    elif name == "Greedy":
        p = nx.community.greedy_modularity_communities(g, weight="weight", resolution=1, cutoff=1)
    else:
        p = nx.community.louvain_communities(g, weight="weight", resolution=1, seed=int(seed), threshold=1e-7)
    return canonical(p), time.perf_counter() - started


def medoid(partitions, ids, active):
    vectors = [vector(p, ids) for p in partitions]
    active_vectors = [vector(p, active) for p in partitions] if active else None
    matrix = np.eye(len(partitions))
    rows = []
    for i, j in itertools.combinations(range(len(partitions)), 2):
        value = adjusted_rand_score(vectors[i], vectors[j])
        matrix[i, j] = matrix[j, i] = value
        rows.append({"SeedA": SEEDS[i], "SeedB": SEEDS[j], "ARI": value,
            "ActiveARI": adjusted_rand_score(active_vectors[i], active_vectors[j]) if active else np.nan})
    means = (matrix.sum(axis=1) - 1) / (len(partitions) - 1)
    chosen = min(range(len(partitions)), key=lambda i: (-means[i], SEEDS[i]))
    return chosen, means, rows


def previous_full(g, name, weight):
    path = ROOT / f"research_outputs/{'greedy' if name == 'Greedy' else 'louvain'}_tuning/{'greedy' if name == 'Greedy' else 'louvain'}_tuning_results.pkl"
    if not path.exists():
        return None
    r = read(path)
    if (r["manifest"]["bundle_sha256"] != context()["bundle_sha256"]
            or r["manifest"].get("networkx_version") != nx.__version__):
        return None
    if name == "Greedy":
        p = canonical(r["partitions"][(weight, 1.0)])
        old = r["tuning_grid"].loc[lambda x:x.Metric.eq(weight) & x.Resolution.eq(1)].iloc[0]
        assert np.isclose(nx.community.modularity(g, p, weight="weight"), old.ReferenceQ)
        return [(None, p, float(old.RuntimeSeconds))], str(path.relative_to(ROOT))
    result = []
    for seed in SEEDS:
        p = canonical(r["partitions_by_seed"][(weight, 1.0, seed)])
        old = r["seed_runs"].loc[lambda x:x.Metric.eq(weight) & x.Resolution.eq(1) & x.AlgorithmSeed.eq(seed)].iloc[0]
        assert np.isclose(nx.community.modularity(g, p, weight="weight"), old.ReferenceQ)
        result.append((seed, p, float(old.RuntimeSeconds)))
    return result, str(path.relative_to(ROOT))


def experiment_job(t, weight, name):
    ctx = context()
    cid = config_id(t, weight)
    destination = OUT / f"partitions/{name.lower()}_{cid}.pkl"
    if destination.exists():
        cached = read(destination)
        if cached.get("signature") == ctx["signature"]:
            return {"Config": cid, "Algorithm": name, "Status": "CACHED"}
    c = read(OUT / "logs/counts/full.pkl")
    g = make_graph(c, t, weight)
    gm = graph_metrics(g)
    active = [n for n, degree in g.degree() if degree > 0]
    reused = previous_full(g, name, weight) if t == 1 else None
    origin = reused[1] if reused else "executed_in_this_benchmark"
    runs = reused[0] if reused else [
        (seed, *algorithm(g, name, seed)) for seed in ([None] if name == "Greedy" else SEEDS)]
    seed_rows = []
    partitions = []
    for seed, p, seconds in runs:
        partitions.append(p)
        seed_rows.append({**gm, "Algorithm": name, "AlgorithmSeed": seed, "RuntimeSeconds": seconds,
                          "RunOrigin": origin, **partition_metrics(g, p)})
    if name == "Louvain":
        index, means, pairwise = medoid(partitions, ctx["ids"], active)
        representative_seed = SEEDS[index]
        for row, mean in zip(seed_rows, means):
            row["MeanARIToOtherSeeds"] = float(mean)
            row["IsRepresentative"] = row["AlgorithmSeed"] == representative_seed
        representative = partitions[index]
    else:
        representative, representative_seed, pairwise = partitions[0], None, []
    original = vector(representative, ctx["ids"])
    original_active = vector(representative, active)
    data_rows, sampled_partitions = [], {}
    for sample_seed in SAMPLE_SEEDS:
        sampled = read(OUT / f"logs/counts/sample_{sample_seed}.pkl")
        graph = make_graph(sampled, t, weight)
        graph_signature = graph_hash(graph)
        p, seconds = algorithm(graph, name, representative_seed)
        assert graph_hash(graph) == graph_signature
        sampled_partitions[sample_seed] = p
        data_rows.append({"Config": cid, "Threshold": t, "Weight": weight, "Algorithm": name,
            "SampleSeed": sample_seed, "SampleInvoices": sampled["N"], "AlgorithmSeed": representative_seed,
            "ARI": adjusted_rand_score(original, vector(p, ctx["ids"])),
            "ActiveARI": adjusted_rand_score(original_active, vector(p, active)) if active else np.nan,
            "ARINodes": len(ctx["ids"]), "ActiveARINodes": len(active), "SampleGraphSHA256": graph_signature,
            "RuntimeSeconds": seconds, **{f"Sample{k}": v for k, v in graph_metrics(graph).items() if k in ["Edges", "ActiveNodes", "ActiveCoverage", "Isolates"]}})
    assert graph_hash(g) == gm["GraphSHA256"]
    dump(destination, {"signature": ctx["signature"], "graph": gm, "algorithm": name, "seed_results": seed_rows,
        "seed_partitions": dict(zip([r["AlgorithmSeed"] for r in seed_rows], partitions)),
        "seed_pairwise": pairwise, "representative": representative, "representative_seed": representative_seed,
        "representative_metrics": partition_metrics(g, representative), "data_results": data_rows,
        "sample_partitions": sampled_partitions})
    return {"Config": cid, "Algorithm": name, "Status": "PASS", "Origin": origin}


def safe_job(t, weight, name):
    try:
        return experiment_job(t, weight, name)
    except Exception as error:
        result = {"Config": config_id(t, weight), "Algorithm": name, "Status": "FAILED",
                  "Reason": repr(error), "Traceback": traceback.format_exc()}
        write_json(OUT / f"logs/failure_{name}_{config_id(t, weight)}.json", result)
        return result


def run_stage(name, workers=4, shard=None, shards=1):
    prepare()
    jobs = [(t, weight, name) for weight in METRICS for t in THRESHOLDS]
    completed = []
    if shard is not None or workers == 1:
        if shard is not None:
            jobs = [job for i, job in enumerate(jobs) if i % shards == shard]
        for job in jobs:
            result = safe_job(*job)
            completed.append(result)
            write_json(OUT / f"logs/{name.lower()}_progress_{shard if shard is not None else 'single'}.json", completed)
            print(f"{name} {len(completed)}/{len(jobs)}: {result['Config']} {result['Status']}", flush=True)
    else:
        # File-backed independent workers avoid restricted Windows named pipes.
        children, handles = [], []
        try:
            for index in range(workers):
                log = (OUT / f"logs/{name.lower()}_worker_{index}.log").open("a", encoding="utf-8")
                handles.append(log)
                args = [sys.executable, str(Path(__file__).resolve()), "--stage", name.lower(),
                        "--workers", "1", "--shard", str(index), "--shards", str(workers)]
                children.append(subprocess.Popen(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0))
            previous_count = -1
            while any(child.poll() is None for child in children):
                count = sum((OUT / f"partitions/{name.lower()}_{config_id(t,w)}.pkl").exists() for t,w,_ in jobs)
                if count != previous_count:
                    print(f"{name}: {count}/15 graph checkpoints complete.", flush=True)
                    previous_count = count
                time.sleep(1)
            for index, child in enumerate(children):
                if child.returncode != 0:
                    raise RuntimeError(f"Worker {index} failed with exit code {child.returncode}; see worker log.")
            for index in range(workers):
                progress = OUT / f"logs/{name.lower()}_progress_{index}.json"
                completed.extend(json.loads(progress.read_text(encoding="utf-8")))
        finally:
            for log in handles:
                log.close()
        write_json(OUT / f"logs/{name.lower()}_progress.json", completed)
        print(f"{name}: {len(completed)}/15 graph configurations finished.", flush=True)
    if any(r["Status"] == "FAILED" for r in completed):
        print("Some configurations failed; see failure logs. No observations were fabricated.", flush=True)
    return completed


def collect():
    ctx = context()
    graph_rows, greedy_rows, seed_rows, representative_rows, data_rows, pair_rows, size_rows = [], [], [], [], [], [], []
    records, all_rows = {}, []
    failures = []
    full = read(OUT / "logs/counts/full.pkl")
    for weight in METRICS:
        for t in THRESHOLDS:
            cid = config_id(t, weight)
            g = make_graph(full, t, weight)
            gm = graph_metrics(g)
            graph_rows.append(gm)
            for name in ["Greedy", "Louvain"]:
                path = OUT / f"partitions/{name.lower()}_{cid}.pkl"
                if not path.exists():
                    failures.append({"Config": cid, "Algorithm": name, "Reason": "Missing completed checkpoint; see failure logs"})
                    all_rows.append({**gm, "Algorithm": name, "Status": "FAILED"})
                    continue
                r = read(path)
                assert r["signature"] == ctx["signature"] and r["graph"]["GraphSHA256"] == gm["GraphSHA256"]
                records[(cid, name)] = r
                d = pd.DataFrame(r["data_results"])
                data_rows += r["data_results"]
                assert len(d) == 10 and d.SampleSeed.tolist() == SAMPLE_SEEDS
                pm = r["representative_metrics"]
                combined = {**gm, "Algorithm": name, "Status": "PASS", **pm,
                    "DataARI": d.ARI.mean(), "DataARISD": d.ARI.std(ddof=1), "DataARIMin": d.ARI.min(),
                    "ActiveDataARI": d.ActiveARI.mean(), "ActiveDataARISD": d.ActiveARI.std(ddof=1),
                    "RepresentativeSeed": r["representative_seed"]}
                if name == "Greedy":
                    greedy_rows.append({**combined, "RuntimeSeconds": r["seed_results"][0]["RuntimeSeconds"], "RunOrigin": r["seed_results"][0]["RunOrigin"]})
                else:
                    seed_rows += r["seed_results"]
                    pairs = pd.DataFrame(r["seed_pairwise"])
                    assert len(pairs) == 190
                    combined.update(SeedARI=pairs.ARI.mean(), SeedARISD=pairs.ARI.std(ddof=1),
                                    ActiveSeedARI=pairs.ActiveARI.mean(), ActiveSeedARISD=pairs.ActiveARI.std(ddof=1),
                                    MeanSeedModularity=np.mean([s["Modularity"] for s in r["seed_results"]]))
                    pair_rows += [{"Config": cid, "Threshold": t, "Weight": weight, **p} for p in r["seed_pairwise"]]
                    for i, community in enumerate(r["representative"], start=1):
                        representative_rows += [{"Config": cid, "Threshold": t, "Weight": weight,
                            "RepresentativeSeed": r["representative_seed"], "Community": i,
                            "ProductGroupID": node, "ProductGroup": ctx["lookup"][node]} for node in sorted(community)]
                for i, community in enumerate(r["representative"], start=1):
                    size_rows.append({"Config": cid, "Threshold": t, "Weight": weight, "Algorithm": name,
                                      "Community": i, "Size": len(community)})
                all_rows.append(combined)
            if (cid, "Greedy") in records and (cid, "Louvain") in records:
                a = pd.DataFrame(records[(cid, "Greedy")]["data_results"]).set_index("SampleSeed")
                b = pd.DataFrame(records[(cid, "Louvain")]["data_results"]).set_index("SampleSeed")
                assert a.SampleGraphSHA256.equals(b.SampleGraphSHA256)
                assert a.SampleInvoices.equals(b.SampleInvoices)
    # At a fixed T, all weights use identical edge masks (verified from arrays, not inferred from counts).
    for t in THRESHOLDS:
        graphs = [make_graph(full, t, w) for w in METRICS]
        assert all(set(g.edges()) == set(graphs[0].edges()) for g in graphs[1:])
    table("graph_configuration_summary", graph_rows)
    table("greedy_results", greedy_rows)
    table("louvain_seed_results", seed_rows)
    table("louvain_representative_partitions", representative_rows)
    table("data_stability_results", data_rows)
    table("louvain_pairwise_seed_ari", pair_rows)
    table("community_size_distribution", size_rows)
    all_metrics = table("rq2_all_metrics", all_rows)
    selection_rows = []
    for gm in graph_rows:
        cid = gm["Config"]
        rows = all_metrics.loc[all_metrics.Config.eq(cid)].set_index("Algorithm")
        valid = set(rows.index) == {"Greedy", "Louvain"} and rows.Status.eq("PASS").all()
        if valid:
            a, b = rows.loc["Greedy"], rows.loc["Louvain"]
            valid = bool(a.Nondegenerate and b.Nondegenerate)
            score = min(a.DataARI, b.DataARI, b.SeedARI)
            active_score = min(a.ActiveDataARI, b.ActiveDataARI, b.ActiveSeedARI)
            minimum_q = min(a.Modularity, b.Modularity)
            reason = "" if valid else "One reference is a single active community or all active singletons, or graph weight is zero"
        else:
            score = active_score = minimum_q = np.nan
            reason = "Algorithm failed or incomplete; see logs"
        selection_rows.append({**gm, "EvaluableNondegenerate": valid, "FailureOrExclusionReason": reason,
            "S": score, "ActiveNodeS": active_score, "MinimumModularity": minimum_q,
            "WeightOrder": METRICS.index(gm["Weight"]), "Selected": False})
    selection = pd.DataFrame(selection_rows)
    candidates = selection.loc[selection.EvaluableNondegenerate & selection.S.notna()]
    if candidates.empty:
        table("configuration_selection", selection)
        raise RuntimeError("No computationally evaluable nondegenerate shared configuration.")
    winner = candidates.sort_values(["S", "ActiveCoverage", "MinimumModularity", "Threshold", "WeightOrder"], ascending=[False, False, False, True, True]).iloc[0]
    selection.loc[selection.Config.eq(winner.Config), "Selected"] = True
    table("configuration_selection", selection)
    table("failed_configurations", pd.DataFrame(failures, columns=["Config", "Algorithm", "Reason"]))
    print(f"Shared selection: {winner.Config}, S={winner.S:.8f}", flush=True)
    return all_metrics, selection, records, winner


def sensitivity(records, winner):
    ctx = context()
    cid, t, weight = winner.Config, int(winner.Threshold), winner.Weight
    c = read(OUT / "logs/counts/without_large.pkl")
    g = make_graph(c, t, weight)
    gm = graph_metrics(g)
    dest = OUT / f"partitions/large_basket_{cid}.pkl"
    if dest.exists():
        result = read(dest)
        assert result["signature"] == ctx["signature"]
        table("large_basket_sensitivity", result["rows"])
        table("large_basket_louvain_seed_results", result["seed_rows"])
        return result
    rows, seed_rows, partitions = [], [], {}
    before_g = make_graph(read(OUT / "logs/counts/full.pkl"), t, weight)
    before_gm = graph_metrics(before_g)
    active = [n for n, degree in before_g.degree() if degree > 0]
    for name in ["Greedy", "Louvain"]:
        if name == "Greedy":
            p, seconds = algorithm(g, name)
            selected_seed = None
        else:
            ps = []
            for seed in SEEDS:
                pp, seconds = algorithm(g, name, seed)
                ps.append(pp)
                seed_rows.append({"Config": cid, "Threshold": t, "Weight": weight, "AlgorithmSeed": seed,
                                  "RuntimeSeconds": seconds, **partition_metrics(g, pp)})
            index, means, pairs = medoid(ps, ctx["ids"], [n for n, degree in g.degree() if degree > 0])
            p, selected_seed = ps[index], SEEDS[index]
            for row, value in zip(seed_rows, means):
                row.update(MeanARIToOtherSeeds=float(value), IsRepresentative=row["AlgorithmSeed"] == selected_seed)
        partitions[name] = p
        pm = partition_metrics(g, p)
        previous = records[(cid, name)]
        original = previous["representative_metrics"]
        rows.append({"Config": cid, "Threshold": t, "Weight": weight, "Algorithm": name,
            "InvoicesBefore": len(ctx["invoices"]), "InvoicesAfter": c["N"],
            "InvoicesRemoved": ctx["large_removed"], "InvoiceShareRemoved": ctx["large_removed_share"],
            "PairOccurrencesRemoved": ctx["large_pair_occurrences"],
            "PairOccurrenceShareRemoved": ctx["large_pair_occurrences"] / ctx["full_pair_occurrences"],
            "EdgesBefore": before_gm["Edges"], "EdgesAfter": gm["Edges"],
            "DeltaEdges": gm["Edges"] - before_gm["Edges"],
            "CoverageBefore": before_gm["ActiveCoverage"], "CoverageAfter": gm["ActiveCoverage"],
            "DeltaCoverage": gm["ActiveCoverage"] - before_gm["ActiveCoverage"],
            "ActiveNodesBefore": before_gm["ActiveNodes"], "ActiveNodesAfter": gm["ActiveNodes"],
            "IsolatesBefore": before_gm["Isolates"], "IsolatesAfter": gm["Isolates"],
            "ModularityBefore": original["Modularity"], "ModularityAfter": pm["Modularity"],
            "DeltaModularity": pm["Modularity"] - original["Modularity"],
            "CommunitiesBefore": original["Communities"], "CommunitiesAfter": pm["Communities"],
            "DeltaCommunities": pm["Communities"] - original["Communities"],
            "ARI": adjusted_rand_score(vector(previous["representative"], ctx["ids"]), vector(p, ctx["ids"])),
            "ActiveARI": adjusted_rand_score(vector(previous["representative"], active), vector(p, active)),
            "RepresentativeSeedBefore": previous["representative_seed"], "RepresentativeSeedAfter": selected_seed})
    result = {"signature": ctx["signature"], "rows": rows, "seed_rows": seed_rows, "partitions": partitions}
    dump(dest, result)
    table("large_basket_sensitivity", rows)
    table("large_basket_louvain_seed_results", seed_rows)
    return result


def community_summaries(g, records, cid):
    rows = []
    for name in ["Greedy", "Louvain"]:
        p = records[(cid, name)]["representative"]
        assignment = {node: i for i, c in enumerate(p, 1) for node in c}
        internal = dict.fromkeys(range(1, len(p) + 1), 0.0)
        external = internal.copy()
        for a, b, d in g.edges(data=True):
            i, j, w = assignment[a], assignment[b], d["weight"]
            if i == j:
                internal[i] += w
            else:
                external[i] += w
                external[j] += w
        for i, c in enumerate(p, 1):
            rows.append({"Config": cid, "Algorithm": name, "Community": i, "Size": len(c),
                "InternalEdgeWeight": internal[i], "InternalWeightedDegree": 2 * internal[i],
                "ExternalIncidentWeight": external[i]})
    return table("selected_community_summary", rows)


def validate_and_manifest(winner):
    ctx = context()
    assert sha(ROOT / "data/processed/louvain_preparation.pkl") == ctx["bundle_sha256"]
    for name, digest in ctx["protected"].items():
        assert sha(ROOT / name) == digest, f"Protected file changed: {name}"
    versions_path = OUT / "logs/software_versions.json"
    versions = json.loads(versions_path.read_text())
    for package in ["matplotlib", "pillow", "pyarrow"]:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    versions["platform"] = platform.platform()
    write_json(versions_path, versions)
    manifest = {"protocol": PROTOCOL, "signature": ctx["signature"], "selected_configuration": str(winner.Config),
        "selected_threshold": int(winner.Threshold), "selected_weight": winner.Weight, "selected_S": float(winner.S),
        "source_sha256": ctx["source_sha256"], "bundle_sha256": ctx["bundle_sha256"],
        "software_versions": json.loads((OUT / "logs/software_versions.json").read_text()),
        "code_sha256": sha(Path(__file__)), "figure_code_sha256": sha(ROOT / "scripts/rq2_figures.py"),
        "validation": "PASS", "protected_files_unchanged": True}
    write_json(OUT / "logs/run_manifest.json", manifest)
    return manifest


def report():
    prepare()
    metrics, selection, records, winner = collect()
    sens = sensitivity(records, winner)
    # Imported here to keep experiment workers free of plotting dependencies.
    from rq2_figures import generate
    generate(metrics, selection, records, winner, sens)
    validate_and_manifest(winner)
    inventory = []
    inventory_path = OUT / "logs/generated_files.json"
    for path in sorted(list(OUT.rglob("*")) + list((ROOT / "outputs/rq1").glob("*.png")) + list((ROOT / "outputs/rq2").glob("*.png"))):
        if path.is_file() and path != inventory_path and path.suffix != ".tmp":
            inventory.append({"relative_path": str(path.relative_to(ROOT)), "absolute_path": str(path.resolve()),
                              "bytes": path.stat().st_size, "sha256": sha(path)})
    write_json(inventory_path, inventory)
    print(f"Benchmark and PNG exports complete: {OUT}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["prepare", "greedy", "louvain", "report", "all"], default="all")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--shard", type=int)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    if args.stage in ["greedy", "all"]:
        run_stage("Greedy", args.workers, args.shard, args.shards)
    if args.stage in ["louvain", "all"]:
        run_stage("Louvain", args.workers, args.shard, args.shards)
    if args.stage in ["report", "all"]:
        report()


if __name__ == "__main__":
    main()
