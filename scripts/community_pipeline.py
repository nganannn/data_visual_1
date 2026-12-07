"""Temporal community benchmark, model handoff and recommendation utilities."""
from pathlib import Path
import hashlib
import json
import math
import argparse
import itertools
import os
import traceback
import subprocess
import sys
import time
from collections import defaultdict, deque

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
import network_utils as utils

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/rq2_temporal"
FIG = ROOT / "outputs/rq2"
# Preserve the original fitting fingerprint so a selection-only change reuses experiments.
FIT_PROTOCOL = {"revision": "rq3_nested_temporal_v2", "train_fraction": 0.6, "validation_fraction":0.2, "anchor_seed": 42,
            "top_k": [5, 10], "gamma": 1, "louvain_seeds": list(range(20)),
            "candidate_rule": "verified direct neighbors retained by training CoCount threshold",
            "selection":"max min(Greedy RoundRobin validation Recall@10, Louvain RoundRobin validation Recall@10)",
            "selection_ties":"training active coverage descending; min training Q descending; lower T; CoCount/Jaccard/Lift order",
            "temporal_status": "03 split; train/validation selection; refit train+validation; final test only",
            "test_previously_inspected":True}
PROTOCOL = {**FIT_PROTOCOL, "revision": "max_min_stability_v1",
            "selection": "max min(GreedyDataARI,LouvainDataARI,LouvainSeedARI)",
            "validation_role": "supplementary RoundRobin Recall@10; never used for configuration selection",
            "temporal_status": "03 split; train-only stability selection; refit train+validation; test evaluation"}


def save_table(name, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    keep = {"rq2_all_metrics", "configuration_selection", "community_size_distribution",
            "data_stability_results", "louvain_seed_results", "validation_algorithm_metrics",
            "refit_seed_results", "refit_algorithm_metrics", "selected_community_summary"}
    if name in keep or (name == "failed_configurations" and not frame.empty):
        frame.to_csv(OUT / "tables" / f"{name}.csv", index=False, encoding="utf-8-sig")
    return frame


def verified(name):
    return bool(name) and not str(name).startswith("UNRESOLVED")


def interpret(graph, partition, label, freq, invoices, lookup):
    member = {node: i + 1 for i, group in enumerate(partition) for node in group}
    strengths = dict(graph.degree(weight="weight"))
    internal = {n: sum(d["weight"] for v, d in graph[n].items() if member[v] == member[n]) for n in graph}
    nodes, communities = [], []
    for cid, group in enumerate(partition, 1):
        ranked = sorted(group, key=lambda n: (-internal[n], -strengths[n], -freq[n], n))
        valid = [n for n in ranked if verified(lookup[n])]
        for rank, node in enumerate(ranked, 1):
            nodes.append({"Algorithm": label, "Community": cid, "ProductTypeID": node,
                          "ProductType": lookup[node], "IsTypeVerified": verified(lookup[node]),
                          "CommunitySize": len(group), "CoreRank": rank,
                          "InvoiceFrequency": freq[node], "InvoiceShare": freq[node] / invoices,
                          "WeightedStrength": strengths[node], "InternalStrength": internal[node],
                          "ExternalStrength": strengths[node] - internal[node]})
        communities.append({"Algorithm": label, "Community": cid, "Size": len(group),
                            "ActiveNodes": sum(graph.degree(n) > 0 for n in group),
                            "TopVerifiedTypes": " | ".join(lookup[n] for n in valid[:5]),
                            "InterpretationLabel": " / ".join(lookup[n] for n in valid[:3]) or "Unverified or isolated types",
                            "Note": "Descriptive label from central types; requires business review"})
    return nodes, communities, member


def candidate_rows(graph, counts, ids, member, label, lookup):
    positions = {n: i for i, n in enumerate(ids)}
    freq = counts["freq"]
    co = {(ids[a], ids[b]): int(c) for a, b, c in zip(counts["a"], counts["b"], counts["co"])}
    rows = []
    for a, b, data in graph.edges(data=True):
        if not (verified(lookup[a]) and verified(lookup[b])):
            continue
        c = co.get((a, b), co.get((b, a)))
        fa, fb = int(freq[positions[a]]), int(freq[positions[b]])
        lift = c * counts["N"] / (fa * fb)
        for anchor, target, f in [(a, b, fa), (b, a, fb)]:
            rows.append({"Algorithm": label, "AnchorID": anchor, "AnchorType": lookup[anchor],
                         "CandidateID": target, "CandidateType": lookup[target],
                         "AnchorCommunity": member[anchor], "CandidateCommunity": member[target],
                         "SameCommunity": member[anchor] == member[target], "CoCount": c,
                         "Support": c / counts["N"], "Confidence": c / f, "Lift": lift,
                         "Jaccard": c / (fa + fb - c), "GraphWeight":data["weight"]})
    return rows


def recommendation_maps(candidates):
    scores, rr = {}, {}
    for anchor, rows in candidates.groupby("AnchorID", sort=True):
        ordered = rows.sort_values(["Jaccard", "Confidence", "CoCount", "CandidateID"],
                                   ascending=[False, False, False, True])
        scores[anchor] = ordered.CandidateID.tolist()
        buckets = defaultdict(deque)
        for r in ordered.itertuples(index=False):
            buckets[r.CandidateCommunity].append(r.CandidateID)
        # Community order follows each community's highest-ranked candidate.
        order = list(dict.fromkeys(ordered.CandidateCommunity.tolist()))
        chosen = []
        while any(buckets.values()):
            for community in order:
                if buckets[community]:
                    chosen.append(buckets[community].popleft())
        assert len(chosen) == len(set(chosen)) == len(ordered)
        rr[anchor] = chosen
    return scores, rr


def evaluate(test, train_freq, ids, lookup, candidates_by_algorithm, persist=True, only_round_robin=False, output_dir=None):
    def write_evaluation(name, rows):
        if output_dir is None: return save_table(name,rows)
        frame=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
        (Path(output_dir)/"tables").mkdir(parents=True,exist_ok=True)
        frame.to_csv(Path(output_dir)/"tables"/f"{name}.csv",index=False,encoding="utf-8-sig")
        return frame
    popular = sorted([n for n in ids if train_freq[n] > 0 and verified(lookup[n])],
                     key=lambda n: (-train_freq[n], n))
    scenarios, detail = [], []
    for row in test.itertuples(index=False):
        items = sorted(row.Items)
        if len(items) < 2:
            continue
        digest = hashlib.sha256(f"{PROTOCOL['anchor_seed']}:{row.InvoiceNo}".encode()).digest()
        anchor = items[int.from_bytes(digest[:8], "big") % len(items)]
        truth = set(items) - {anchor}
        scenarios.append((row.InvoiceNo, row.InvoiceDate, anchor, truth))
    assert scenarios, "No multi-type test invoices."
    for algorithm, (candidates, member) in candidates_by_algorithm.items():
        score, rr = recommendation_maps(candidates)
        for invoice, date, anchor, truth in scenarios:
            methods = {"RoundRobin": rr.get(anchor, []), "JaccardRank": score.get(anchor, []),
                       "Popularity": [n for n in popular if n != anchor]}
            for method, recommendations in methods.items():
                if only_round_robin and method != "RoundRobin":
                    continue
                assert anchor not in recommendations and len(set(recommendations)) == len(recommendations)
                for k in PROTOCOL["top_k"]:
                    selected = recommendations[:k]
                    hits = sum(n in truth for n in selected)
                    dcg = sum((n in truth) / math.log2(i + 2) for i, n in enumerate(selected))
                    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(truth))))
                    detail.append({"Algorithm": algorithm, "Method": method, "K": k,
                                   "InvoiceNo": invoice, "InvoiceDate": date, "AnchorID": anchor,
                                   "RelevantTypes": len(truth), "ColdAnchor": train_freq.get(anchor, 0) == 0,
                                   "CandidateCount": len(score.get(anchor, [])), "Returned": len(selected),
                                   "Hits": hits, "Precision": hits / k, "Recall": hits / len(truth),
                                   "HitRate": float(hits > 0), "NDCG": dcg / ideal,
                                   "RecommendationAvailable": float(bool(selected)),
                                   "RecommendedCommunities": len({member[n] for n in selected}),
                                   "RecommendationIDs": "|".join(selected)})
    frame = pd.DataFrame(detail)
    if persist:
        write_evaluation("temporal_invoice_metrics", frame)
    metrics = ["Precision", "Recall", "HitRate", "NDCG", "RecommendationAvailable", "Returned", "RecommendedCommunities"]
    summary = frame.groupby(["Algorithm", "Method", "K"], sort=True)[metrics].mean().reset_index()
    summary["TestInvoices"] = len(scenarios)
    summary["ColdAnchorInvoices"] = sum(train_freq.get(a, 0) == 0 for _, _, a, _ in scenarios)
    summary["CatalogCoverage"] = [len(set("|".join(frame.loc[(frame.Algorithm == r.Algorithm) &
        (frame.Method == r.Method) & (frame.K == r.K), "RecommendationIDs"]).split("|")) - {""}) /
        len(popular) for r in summary.itertuples(index=False)]
    if persist:
        write_evaluation("temporal_evaluation", summary)
    monthly = frame.assign(Month=pd.to_datetime(frame.InvoiceDate).dt.to_period("M").astype(str))
    if persist:
        write_evaluation("temporal_monthly_evaluation", monthly.groupby(["Algorithm", "Method", "K", "Month"])[metrics].mean().reset_index())
    return summary, len(scenarios)


def training_metrics(graph, partition):
    assigned = [n for group in partition for n in group]
    assert len(assigned) == len(set(assigned)) == len(graph) and set(assigned) == set(graph)
    active = {n for n in graph if graph.degree(n)>0}
    active_communities = sum(bool(set(group)&active) for group in partition)
    return {"Modularity":nx.community.modularity(graph,partition,weight="weight",resolution=1)
            if graph.size(weight="weight")>0 else float("nan"),
            "Nondegenerate":graph.size(weight="weight")>0 and 1<active_communities<len(active)}


def fitted_partition(graph, ids, algorithm, cache_path, signature):
    cached = utils.read(cache_path) if cache_path.exists() else None
    if cached and cached["signature"] == signature:
        return cached["partition"], cached["seed_statistics"]
    if algorithm == "Greedy":
        partition, seconds = utils.algorithm(graph, algorithm)
        seeds = [{"Algorithm":algorithm,"Seed":None,"RuntimeSeconds":seconds,
                  "Modularity":training_metrics(graph,partition)["Modularity"]}]
    else:
        runs = [utils.algorithm(graph, algorithm, seed) for seed in utils.SEEDS]
        vectors=[]
        for p,_ in runs:
            assignments={n:i for i,group in enumerate(p) for n in group}
            assert set(assignments)==set(ids)
            vectors.append([assignments[n] for n in ids])
        means=np.array([np.mean([adjusted_rand_score(v,other) for j,other in enumerate(vectors) if i!=j])
                        for i,v in enumerate(vectors)])
        chosen=min(range(len(runs)),key=lambda i:(-means[i],i))
        partition = runs[chosen][0]
        seeds = [{"Algorithm":algorithm,"Seed":seed,"MeanSeedARI":float(means[seed]),
                  "IsRepresentative":seed == chosen,"RuntimeSeconds":seconds,
                  "Modularity":training_metrics(graph,p)["Modularity"]}
                 for seed,(p,seconds) in enumerate(runs)]
    utils.dump(cache_path,{"signature":signature,"partition":partition,"seed_statistics":seeds})
    return partition, seeds


def data_signature(baskets, timeline, ids):
    """Model selection fingerprints contain permitted past data only, not test values."""
    digest = hashlib.sha256(json.dumps({"protocol":FIT_PROTOCOL,"ids":ids,"networkx":nx.__version__},sort_keys=True).encode())
    for frame in [baskets.sort_values(["InvoiceNo","ProductGroupID"]),
                  timeline[["InvoiceNo","InvoiceDate"]].sort_values("InvoiceNo")]:
        digest.update(pd.util.hash_pandas_object(frame,index=False).values.tobytes())
    return digest.hexdigest()


def fit_configuration_worker(threshold, weight):
    # Worker payload contains train-only counts and nodes; no test outcomes.
    payload=utils.read(OUT / "partitions/tuning_input.pkl")
    graph=utils.make_graph(payload["counts"],threshold,weight,ctx={"ids":payload["ids"]})
    cid=utils.config_id(threshold,weight)
    for algorithm in ["Greedy","Louvain"]:
        path=OUT / "partitions" / f"tuning_{algorithm.lower()}_{cid}.pkl"
        fitted_partition(graph,payload["ids"],algorithm,path,payload["signature"]+cid)
    print(f"Train-only fitting complete: {cid}",flush=True)


def fit_configurations_parallel(counts, ids, signature, workers=3):
    utils.dump(OUT / "partitions/tuning_input.pkl",{"counts":counts,"ids":ids,"signature":signature})
    pending=[]
    for weight in utils.METRICS:
        for threshold in utils.THRESHOLDS:
            cid=utils.config_id(threshold,weight)
            paths=[OUT / "partitions" / f"tuning_{a}_{cid}.pkl" for a in ["greedy","louvain"]]
            if not all(p.exists() and utils.read(p).get("signature")==signature+cid for p in paths):
                pending.append((threshold,weight))
    running=[]
    logs=OUT / "logs"; logs.mkdir(exist_ok=True)
    while pending or running:
        while pending and len(running)<workers:
            threshold,weight=pending.pop(0); cid=utils.config_id(threshold,weight)
            log=(logs/f"fitting_{cid}.log").open("w",encoding="utf-8")
            process=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),"--fit-config",str(threshold),weight],
                                     cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                                     creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            running.append((process,log,cid))
            print(f"Started train-only fitting: {cid}",flush=True)
        for process,log,cid in running[:]:
            status=process.poll()
            if status is not None:
                log.close(); running.remove((process,log,cid))
                if status!=0:
                    for other,handle,_ in running:
                        other.terminate(); other.wait(); handle.close()
                    raise RuntimeError(f"Training failed: {cid}; see {logs/f'fitting_{cid}.log'}")
                print(f"Completed train-only fitting: {cid}",flush=True)
        if running:
            time.sleep(0.5)


def select_configuration(selection):
    """Rank train-only stability, retaining the benchmark's eligibility rules."""
    eligible = selection.loc[selection.EvaluableNondegenerate & selection.S.notna()]
    assert len(selection) == 15 and selection.Config.is_unique
    if eligible.empty:
        raise RuntimeError("No computationally evaluable nondegenerate shared configuration.")
    return eligible.sort_values(
        ["S", "ActiveCoverage", "MinimumModularity", "Threshold", "WeightOrder"],
        ascending=[False, False, False, True, True]).iloc[0]


def validation_diagnostics(train, validation, baskets, lookup):
    """Reuse matching validation results, independently of the selection policy."""
    fit_baskets = baskets[baskets.InvoiceNo.isin(train.InvoiceNo)].copy()
    ids = sorted(fit_baskets.ProductGroupID.unique())
    signature = data_signature(baskets, pd.concat([train, validation]), ids)
    cache = OUT / "partitions/configuration_selection.pkl"
    if cache.exists():
        cached = read(cache)
        if cached.get("signature") == signature:
            results = pd.DataFrame(cached["metrics"])
            assert len(results) == 60 and results.Config.nunique() == 15
            return save_table("validation_algorithm_metrics", results)
    counts = utils.counts(fit_baskets, ids, train.InvoiceNo.to_numpy())
    fit_configurations_parallel(counts, ids, signature)
    freq = dict(zip(ids, map(int, counts["freq"])))
    evaluations = []
    for weight in METRICS:
        for threshold in THRESHOLDS:
            cid = config_id(threshold, weight)
            graph = make_graph(counts, threshold, weight, ctx={"ids": ids})
            maps = {}
            for name in ["Greedy", "Louvain"]:
                path = OUT / "partitions" / f"tuning_{name.lower()}_{cid}.pkl"
                partition, _ = fitted_partition(graph, ids, name, path, signature + cid)
                member = {n: i + 1 for i, group in enumerate(partition) for n in group}
                maps[name] = (pd.DataFrame(candidate_rows(graph, counts, ids, member, name, lookup)), member)
            metrics, _ = evaluate(validation, freq, ids, lookup, maps, persist=False, only_round_robin=True)
            metrics["Config"] = cid
            evaluations.extend(metrics.to_dict("records"))
    utils.dump(cache, {"signature": signature, "metrics": evaluations,
                       "role": "validation diagnostics only; selection labels are not consumed"})
    return save_table("validation_algorithm_metrics", evaluations)



METRICS=utils.METRICS
THRESHOLDS=utils.THRESHOLDS
SEEDS=utils.SEEDS
SAMPLE_SEEDS=utils.SAMPLE_SEEDS
CTX=None
read=utils.read
dump=utils.dump
write_json=utils.write_json
config_id=utils.config_id
graph_hash=utils.graph_hash
graph_metrics=utils.graph_metrics
canonical=utils.canonical

def table(name,rows):
    return save_table(name,rows)

def context():
    global CTX
    if CTX is None: CTX=read(OUT / "train_context.pkl")
    return CTX

def make_graph(c,t,weight,ctx=None):
    return utils.make_graph(c,t,weight,ctx=ctx or context())

def vector(partition, ids):
    assignments = {node: i for i, community in enumerate(partition) for node in community}
    assert len(assignments) == sum(map(len, partition)), "Partition contains duplicate nodes."
    assert len(ids) == len(set(ids)), "Evaluation nodes contain duplicates."
    assert set(ids).issubset(assignments), "Partition is missing evaluation nodes."
    return np.array([assignments[node] for node in ids], dtype=int)


def partition_metrics(g, p):
    assert {node for community in p for node in community} == set(g)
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


algorithm = utils.algorithm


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
    means = np.array([np.mean([matrix[i,j] for j in range(len(partitions)) if i != j]) for i in range(len(partitions))])
    chosen = min(range(len(partitions)), key=lambda i: (-means[i], SEEDS[i]))
    return chosen, means, rows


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
    origin = "executed_in_this_benchmark"
    runs = [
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
        failed = [r for r in completed if r["Status"] == "FAILED"]
        first = failed[0]
        raise RuntimeError(f"{name}: {len(failed)} configuration(s) failed. "
                           f"{first['Config']}: {first['Reason']}. See failure logs.")
    return completed


def collect():
    ctx = context()
    graph_rows, seed_rows, data_rows, size_rows = [], [], [], []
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
                if name == "Louvain":
                    seed_rows += r["seed_results"]
                    pairs = pd.DataFrame(r["seed_pairwise"])
                    assert len(pairs) == 190
                    combined.update(SeedARI=pairs.ARI.mean(), SeedARISD=pairs.ARI.std(ddof=1),
                                    ActiveSeedARI=pairs.ActiveARI.mean(), ActiveSeedARISD=pairs.ActiveARI.std(ddof=1),
                                    MeanSeedModularity=np.mean([s["Modularity"] for s in r["seed_results"]]))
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
    table("louvain_seed_results", seed_rows)
    table("data_stability_results", data_rows)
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
        raise RuntimeError("No computationally evaluable nondegenerate shared configuration.")
    winner = candidates.sort_values(["S", "ActiveCoverage", "MinimumModularity", "Threshold", "WeightOrder"], ascending=[False, False, False, True, True]).iloc[0]
    table("failed_configurations", pd.DataFrame(failures, columns=["Config", "Algorithm", "Reason"]))
    print(f"Training stability diagnostic: {winner.Config}, S={winner.S:.8f}", flush=True)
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
                "ActiveNodes": sum(g.degree(n) > 0 for n in c),
                "Isolates": sum(g.degree(n) == 0 for n in c),
                "InternalEdgeWeight": internal[i], "InternalWeightedDegree": 2 * internal[i],
                "ExternalIncidentWeight": external[i]})
    return table("selected_community_summary", rows)




def load_partitions():
    from temporal_data_split import SPLIT,MANIFEST,SOURCE
    meta=json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert utils.sha(SPLIT)==meta["split_sha256"] and utils.sha(SOURCE)==meta["source_sha256"]
    assert utils.sha(ROOT/"data/mapping/product_group_map.csv")==meta["mapping_sha256"]
    split=pd.read_csv(SPLIT,dtype={"InvoiceNo":str},parse_dates=["InvoiceDate","InvoiceStart"])
    raw=pd.read_csv(SOURCE,usecols=["InvoiceNo","ProductGroupID","ProductGroup"],dtype=str)
    baskets=raw[["InvoiceNo","ProductGroupID"]].drop_duplicates()
    timeline=baskets.groupby("InvoiceNo").ProductGroupID.agg(set).to_frame("Items").join(split.set_index("InvoiceNo")[["InvoiceDate","Split"]]).reset_index()
    return raw,baskets,timeline,split,meta


def prepare():
    global CTX
    for folder in ["partitions","tables","logs","logs/counts"]: (OUT/folder).mkdir(parents=True,exist_ok=True)
    existing=OUT/"train_context.pkl"
    if existing.exists():
        cached=read(existing)
        for name,digest in cached["protected"].items(): assert utils.sha(ROOT/name)==digest,name
        CTX=cached
        return CTX
    raw,baskets,timeline,split,meta=load_partitions()
    train=timeline[timeline.Split.eq("train")]
    selected=baskets[baskets.InvoiceNo.isin(train.InvoiceNo)]
    ids=sorted(selected.ProductGroupID.unique())
    lookup=raw[raw.InvoiceNo.isin(train.InvoiceNo)].drop_duplicates("ProductGroupID").set_index("ProductGroupID").ProductGroup.to_dict()
    full=utils.counts(selected,ids,train.InvoiceNo.to_numpy())
    signature=data_signature(selected,train,ids)+"_bootstrap_v1"
    sizes=selected.groupby("InvoiceNo").size(); large=set(sizes[sizes.gt(100)].index)
    remaining=train.loc[~train.InvoiceNo.isin(large),"InvoiceNo"].to_numpy()
    without=utils.counts(selected[selected.InvoiceNo.isin(remaining)],ids,remaining)
    from temporal_data_split import SOURCE,SPLIT,MANIFEST
    protected={str(p.relative_to(ROOT)):utils.sha(p) for p in [SOURCE,SPLIT,MANIFEST,ROOT/"data/mapping/product_group_map.csv"]}
    CTX={"signature":signature,"ids":ids,"lookup":lookup,"invoices":sorted(train.InvoiceNo),
         "rows":int(raw.InvoiceNo.isin(train.InvoiceNo).sum()),"protected":protected,
         "source_sha256":meta["source_sha256"],"split_sha256":meta["split_sha256"],
         "large_removed":len(large),"large_removed_share":len(large)/len(train),
         "large_pair_occurrences":full["pair_occurrences"]-without["pair_occurrences"],
         "full_pair_occurrences":full["pair_occurrences"]}
    dump(existing,CTX); dump(OUT/"logs/counts/full.pkl",full); dump(OUT/"logs/counts/without_large.pkl",without)
    sample_ids={}
    invoices=np.array(sorted(train.InvoiceNo)); n=int(len(invoices)*.8)
    for seed in SAMPLE_SEEDS:
        chosen=np.sort(np.random.default_rng(seed).choice(invoices,size=n,replace=False))
        sample_ids[str(seed)]=chosen.tolist()
        dump(OUT/f"logs/counts/sample_{seed}.pkl",utils.counts(selected[selected.InvoiceNo.isin(chosen)],ids,chosen))
    write_json(OUT/"logs/invoice_subsamples.json",sample_ids)
    table("temporal_split",split)
    write_json(OUT/"logs/protocol.json",{"protocol":PROTOCOL,"stability_samples":10,"sample_fraction":.8,
               "fitting_split":"train","counts":meta["counts"],"producer":"05_rq2_benchmark_tuning.ipynb"})
    return CTX


def select_and_lock(metrics, selection):
    selected = select_configuration(selection)
    raw, baskets, timeline, split, meta = load_partitions()
    train = timeline[timeline.Split.eq("train")]
    validation = timeline[timeline.Split.eq("validation")]
    past = timeline[timeline.Split.ne("test")]
    lookup = raw[raw.InvoiceNo.isin(past.InvoiceNo)].drop_duplicates("ProductGroupID").set_index("ProductGroupID").ProductGroup.to_dict()
    diagnostic = validation_diagnostics(train, validation, baskets[baskets.InvoiceNo.isin(past.InvoiceNo)], lookup)
    recalls = diagnostic.loc[diagnostic.K.eq(10)].pivot(index="Config", columns="Algorithm", values="Recall")
    recalls = recalls.rename(columns={"Greedy": "GreedyValidationRecall10", "Louvain": "LouvainValidationRecall10"})
    selection = selection.drop(columns=["Selected", "ValidationScore", "GreedyValidationRecall10", "LouvainValidationRecall10"], errors="ignore").merge(recalls, on="Config", validate="one_to_one")
    selection["ValidationScore"] = selection[["GreedyValidationRecall10", "LouvainValidationRecall10"]].min(axis=1)
    selection["Selected"] = selection.Config.eq(selected.Config)
    table("configuration_selection", selection)
    winner = selection.loc[selection.Selected].iloc[0]
    selected_metrics = metrics.loc[metrics.Config.eq(winner.Config)].set_index("Algorithm")
    score = min(selected_metrics.loc["Greedy", "DataARI"], selected_metrics.loc["Louvain", "DataARI"], selected_metrics.loc["Louvain", "SeedARI"])
    assert score == winner.S
    lock = {"producer": "05_rq2_benchmark_tuning.ipynb", "configuration": winner.Config,
            "threshold": int(winner.Threshold), "weight": winner.Weight,
            "stability_score": float(winner.S), "objective": PROTOCOL["selection"],
            "tie_breaks": PROTOCOL["selection_ties"],
            "validation_score": float(winner.ValidationScore), "validation_role": PROTOCOL["validation_role"],
            "split_sha256": meta["split_sha256"], "source_sha256": meta["source_sha256"],
            "test_used_for_selection": False}
    write_json(OUT / "configuration_lock.json", lock)
    dump(OUT / "partitions/configuration_selection_stability.pkl",
         {"revision": PROTOCOL["revision"], "lock": lock, "selection": selection})
    write_json(OUT / "logs/protocol.json", {"protocol": PROTOCOL, "stability_samples": 10,
               "sample_fraction": .8, "fitting_split": "train", "counts": meta["counts"],
               "producer": "05_rq2_benchmark_tuning.ipynb"})
    print(f"Locked {winner.Config}; Max-Min Stability={winner.S:.16f}; test excluded.", flush=True)
    return selection, winner, lock


def refit_locked_model(lock):
    raw,baskets,timeline,split,meta=load_partitions()
    past=timeline[timeline.Split.ne("test")]
    lookup=raw[raw.InvoiceNo.isin(past.InvoiceNo)].drop_duplicates("ProductGroupID").set_index("ProductGroupID").ProductGroup.to_dict()
    winner=pd.Series({"Config":lock["configuration"],"Threshold":lock["threshold"],"Weight":lock["weight"]})
    fit_baskets=baskets[baskets.InvoiceNo.isin(past.InvoiceNo)]; ids=sorted(fit_baskets.ProductGroupID.unique())
    c=utils.counts(fit_baskets,ids,past.InvoiceNo.to_numpy()); graph=make_graph(c,int(winner.Threshold),winner.Weight,ctx={"ids":ids})
    model_signature=data_signature(fit_baskets,past,ids)+winner.Config
    partitions={}; seeds=[]
    for name in ["Greedy","Louvain"]:
        partition,stats=fitted_partition(graph,ids,name,OUT/f"partitions/train_{name.lower()}.pkl",model_signature)
        assert set().union(*partition)==set(ids)
        partitions[name]=partition; seeds.extend(stats)
    table("refit_seed_results",seeds)
    active = {n for n, degree in graph.degree() if degree > 0}
    table("refit_algorithm_metrics", [
        {**graph_metrics(graph), "Algorithm": name, **training_metrics(graph, partition),
         "Communities": len(partition),
         "ActiveCommunities": sum(bool(group & active) for group in partition),
         "LargestCommunitySize": max(map(len, partition)),
         "SingletonShare": sum(len(group) == 1 for group in partition) / len(ids)}
        for name, partition in partitions.items()])
    model={"producer":"05_rq2_benchmark_tuning.ipynb","lock":lock,"model_signature":model_signature,
           "graph":graph,"graph_sha256":graph_hash(graph),"counts":c,"ids":ids,"lookup":{n:lookup[n] for n in ids},"partitions":partitions,
           "seed_statistics":seeds,"fit_invoice_ids":sorted(past.InvoiceNo),"source_sha256":meta["source_sha256"],
           "split_sha256":meta["split_sha256"],"fit_split":"train+validation"}
    path=OUT/"models_for_rq3.pkl"
    previous=read(path) if path.exists() else None
    unchanged=(previous is not None and previous["model_signature"]==model_signature
               and previous["lock"]==lock and graph_hash(previous["graph"])==graph_hash(graph)
               and all(vector(previous["partitions"][name],ids).tolist()==vector(partitions[name],ids).tolist()
                       for name in partitions))
    if not unchanged:
        dump(path,model)
    print(f"Refit model: {len(past):,} invoices, {len(ids)} product types.",flush=True)
    return previous if unchanged else model


def export_results(metrics, selection, records, winner, model):
    ctx=context()
    _,_,timeline,_,meta=load_partitions()
    train=timeline[timeline.Split.eq("train")]; validation=timeline[timeline.Split.eq("validation")]
    past=timeline[timeline.Split.ne("test")]; ids=model["ids"]
    from temporal_rq2_figures import generate
    generate(metrics,selection,records,winner)
    comparison=metrics.loc[metrics.Config.eq(winner.Config)]
    refit_comparison = pd.read_csv(OUT / "tables/refit_algorithm_metrics.csv")
    summary=["# Temporal RQ2 benchmark and handoff to RQ3","",
      f"Train: {len(train):,} invoices / {len(ctx['ids'])} types. Validation: {len(validation):,} invoices. Test excluded from fitting and selection.",
      f"Selected **{winner.Config}**, Max-Min Stability S={winner.S:.16f}. Supplementary validation min Recall@10={winner.ValidationScore:.8f}.",
      "15 graph configurations; gamma=1. Each train graph uses 20 Louvain seeds (ARI medoid) and 10 identical 80% train-invoice subsamples for both algorithms.",
      "Selection maximizes S=min(GreedyDataARI,LouvainDataARI,LouvainSeedARI), using unrounded train-only stability. Ties use active coverage, minimum Q, lower T, then CoCount/Jaccard/Lift. Validation Recall@10 is supplementary and never selects the configuration.",
      "The locked configuration is refitted on train+validation and exported to models_for_rq3.pkl. Notebook 06 only interprets that model and evaluates test.",
      "","## Selected training graph", "", comparison.to_string(index=False),
      "","## Train + validation refit", "", refit_comparison.to_string(index=False),
      "Only communities containing active nodes are interpreted; isolated singletons are reported separately.",
      "","## Limitations","",
      "The historical test period was previously inspected; a new period is needed for a prospective confirmatory claim. The manual description-based taxonomy is treated as frozen metadata; historical availability is not independently established. Stability is not accuracy, and basket recovery is not causal revenue uplift.",
      "","Figures: outputs/rq2 (PNG only). Tables and model: outputs/rq2_temporal."]
    (OUT/"RQ2_RESULTS_SUMMARY.md").write_text("\n".join(summary),encoding="utf-8")
    write_json(OUT/"run_manifest.json",{"producer":"05_rq2_benchmark_tuning.ipynb","validation":"PASS","configuration":winner.Config,
       "source_sha256":meta["source_sha256"],"split_sha256":meta["split_sha256"],"script_sha256":utils.sha(Path(__file__)),
       "objective":PROTOCOL["selection"], "stability_score":float(winner.S), "graph_sha256":graph_hash(model["graph"]),
       "model_sha256":utils.sha(OUT/"models_for_rq3.pkl"),"selection_train_invoices":len(train),"validation_invoices":len(validation),
       "refit_invoices":len(past),"train_nodes":len(ctx["ids"]),"refit_nodes":len(ids),"test_used":False,
       "outputs": sorted(str(path.relative_to(ROOT)).replace("\\", "/") for path in
                         list(FIG.glob("*.png")) + list((OUT / "tables").glob("*.csv")) +
                         [OUT / "configuration_lock.json", OUT / "models_for_rq3.pkl", OUT / "RQ2_RESULTS_SUMMARY.md"])})
    print("Notebook 05 report and model handoff complete; test has not been evaluated here.",flush=True)


def report_and_handoff():
    prepare()
    metrics,selection,records,_=collect()
    selection,winner,lock=select_and_lock(metrics,selection)
    model=refit_locked_model(lock)
    export_results(metrics,selection,records,winner,model)


def scoring_signature():
    import ast
    tree=ast.parse(Path(__file__).read_text(encoding="utf-8"))
    names={"verified","interpret","candidate_rows","recommendation_maps","evaluate"}
    source="\n".join(ast.dump(n,include_attributes=False) for n in tree.body
                     if isinstance(n,ast.FunctionDef) and n.name in names)
    return hashlib.sha256(source.encode()).hexdigest()


if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--stage",choices=["prepare","greedy","louvain","report","all"],default="all")
    parser.add_argument("--workers",type=int,default=3); parser.add_argument("--shard",type=int); parser.add_argument("--shards",type=int,default=1)
    parser.add_argument("--fit-config",nargs=2)
    args=parser.parse_args()
    if args.fit_config: fit_configuration_worker(int(args.fit_config[0]),args.fit_config[1])
    else:
        prepare()
        if args.stage in ["greedy","all"]: run_stage("Greedy",args.workers,args.shard,args.shards)
        if args.stage in ["louvain","all"]: run_stage("Louvain",args.workers,args.shard,args.shards)
        if args.stage in ["report","all"]: report_and_handoff()
