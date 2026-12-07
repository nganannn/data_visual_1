"""RQ3: interpret and evaluate only the locked Louvain model from notebook 05."""
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import network_utils as utils
from community_pipeline import interpret,candidate_rows,recommendation_maps,evaluate,PROTOCOL,scoring_signature
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/rq3_cross_selling"
FIG=ROOT/"outputs/rq3"
ALGORITHM="Louvain"

def save_table(name,rows):
    frame=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(OUT/"tables"/f"{name}.csv",index=False,encoding="utf-8-sig")
    return frame

def plot_opportunities(opportunities):
    pairs=opportunities.loc[opportunities.Algorithm.eq(ALGORITHM) & opportunities.Lift.gt(1)].copy()
    pairs=pairs.sort_values(["Jaccard","Confidence","CoCount","AnchorID","CandidateID"],
                            ascending=[False,False,False,True,True])
    pairs["Pair"]=pairs.apply(lambda row:tuple(sorted([row.AnchorID,row.CandidateID])),axis=1)
    pairs=pairs.drop_duplicates("Pair").head(10)
    assert not pairs.empty, "No eligible cross-selling opportunities."
    fig,(ax,stats)=plt.subplots(1,2,figsize=(11,5.5),sharey=True,
                                gridspec_kw={"width_ratios":[3,2]})
    positions=np.arange(len(pairs))
    ax.barh(positions,pairs.Jaccard,color="#D55E00",height=.65)
    ax.set_yticks(positions,labels=pairs.AnchorType+" \u2192 "+pairs.CandidateType,fontsize=8)
    ax.invert_yaxis()
    ax.set(xlabel="Jaccard similarity",xlim=(0,pairs.Jaccard.max()*1.12))
    ax.spines[["top","right"]].set_visible(False)
    stats.set_axis_off()
    for x,label in [(0,"CoCount"),(.35,"Confidence"),(.75,"Lift")]:
        stats.text(x,1.02,label,transform=stats.transAxes,fontsize=9,fontweight="bold")
    for y,row in enumerate(pairs.itertuples(index=False)):
        for x,value in [(0,f"{row.CoCount:,}"),(.35,f"{row.Confidence:.1%}"),(.75,f"{row.Lift:.2f}")]:
            stats.text(x,y,value,transform=stats.get_yaxis_transform(),va="center",fontsize=9)
    fig.suptitle("Potential cross-selling pairs (Louvain)",fontsize=12)
    fig.tight_layout(rect=(0,0,1,.94))
    FIG.mkdir(parents=True,exist_ok=True)
    path=FIG/"potential_cross_selling_pairs.png"
    fig.savefig(path,dpi=300,bbox_inches="tight"); plt.close(fig)
    return path


def plot_results(summary, nodes):
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    for metric in ["Recall", "NDCG", "HitRate"]:
        fig, ax = plt.subplots(figsize=(7.16,3.5))
        view = summary[summary.K.eq(10)].set_index("Method")[metric]
        view.plot.bar(ax=ax, color="#D55E00", rot=0)
        ax.set(title=f"Louvain cross-selling: {metric}@10",xlabel="Recommendation method",ylabel=metric)
        fig.tight_layout(); fig.savefig(FIG/f"temporal_{metric.lower()}_at10.png",dpi=300,bbox_inches="tight"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.16,4))
    top = nodes[nodes.IsTypeVerified].nlargest(10,"InternalStrength").sort_values("InternalStrength")
    ax.barh(top.ProductType,top.InternalStrength,color="#D55E00")
    ax.set(title="Louvain: key product types",xlabel="Within-community weighted strength")
    fig.tight_layout(); fig.savefig(FIG/"key_product_types.png",dpi=300,bbox_inches="tight"); plt.close(fig)


def write_summary(summary, winner, train, test, train_only, validation, cutoff, multi_timestamp_invoices, evaluated):
    result_columns = ["Algorithm", "Method", "K", "Precision", "Recall", "HitRate", "NDCG", "CatalogCoverage"]
    result_table = ["| " + " | ".join(result_columns) + " |", "| " + " | ".join(["---"] * len(result_columns)) + " |"]
    for row in summary[result_columns].itertuples(index=False, name=None):
        result_table.append("| " + " | ".join(f"{v:.5f}" if isinstance(v, float) else str(v) for v in row) + " |")
    text = ["# RQ3 - Community interpretation and cross-selling", "",
            f"Louvain configuration provided by notebook 05: {winner.Config}, gamma=1. Refit train + validation invoices: {len(train):,}; test invoices: {len(test):,}; cutoff: {cutoff}.",
            f"Invoice date is the latest line timestamp (invoice completion). {multi_timestamp_invoices} invoices have multiple line timestamps. Equal timestamps stay in the same split; every training line predates the cutoff.",
            f"Evaluated {evaluated:,} multi-type test invoices. Excluded {len(test)-evaluated:,} single-type invoices because no other type can be recovered.", "",
            "## Model selection", "",
            f"Notebook 03 defines {len(train_only):,} train, {len(validation):,} validation and {len(test):,} test invoices. Notebook 05 searched 15 graph configurations using train-only graphs and 20-seed medoid Louvain. Select the shared configuration by Max-Min Stability: the unrounded minimum of Greedy Data ARI, Louvain Data ARI and Louvain Seed ARI. Validation RoundRobin Recall@10 is supplementary only. Tie-break by training coverage, minimum training Q, lower T, then weight order. RQ2 refits both algorithms on train + validation; RQ3 consumes only its Louvain partition. Candidate ranking remains Jaccard across graph weighting schemes. No test score enters selection.",
            "", "## Interpretation", "",
            "Only Louvain communities from the RQ2 train+validation refit are interpreted here. The train-only comparison partition is not reused directly on test. Key types are ranked by within-community weighted strength, followed by total strength and frequency. Community labels are descriptive lists of central types, not validated business categories. Unresolved labels remain in graph computation but are excluded from recommendable candidates.", "",
            "Candidate links require refit-period CoCount >= T. Support, directional Confidence, Lift and Jaccard are recomputed using training invoices only. Top opportunities additionally require Lift > 1; this is an exploratory association filter, not a causal claim.", "",
            "## Round-Robin and evaluation", "",
            "Group an anchor's eligible neighbors by candidate community; rank within each bucket by Jaccard, Confidence, CoCount and product ID. Visit buckets in order of their best candidate and take one item per bucket per round. No candidates are added by fallback. JaccardRank uses the same candidate pool; Popularity recommends globally frequent verified training types, so its larger pool is explicit.", "",
            "For each multi-type future invoice, one anchor is selected by a fixed SHA-256 rule independent of model scores; all other types form the hidden relevant set. Candidate generation never sees that hidden set. Each invoice has equal weight. Cold anchors remain in denominators. Precision divides by K even when fewer than K recommendations exist; Recall divides by all hidden types, including unseen or unresolved types. NDCG uses binary relevance. Availability, returned length, catalog coverage and recommended-community counts expose sparse or diversified lists. Monthly metrics use the same frozen training model.", "",
            "## Results", "", "\n".join(result_table), "",
            "## Limitations", "",
            "Notebook 05 owns train/validation search, locking and refitting. This notebook reads its exported model and only evaluates test; it neither selects a configuration nor fits communities. However, this historical test period was already inspected in the previous exploratory run; this corrected pipeline does not make it a newly unseen prospective test. The description-based manual taxonomy is treated as frozen external metadata, but its availability before the cutoff has not been independently established. Future-only types are excluded from fitted graphs and recommendation catalogs. A new independent period is required for confirmatory claims. One-anchor basket recovery measures co-purchase relevance, not sequential purchase prediction, customer response, revenue, profit or causal sales uplift. Large invoices can influence graph fitting. No significance claim follows from these descriptive means. Round-Robin need not outperform pure ranking; it can trade relevance for diversity. Do not interpret community membership as a guaranteed cross-selling opportunity.", "",
            "## Outputs", "", "Tables: outputs/rq3_cross_selling/tables. Figures: outputs/rq3 (PNG only). Reproduce: python scripts/rq3_cross_selling.py."]
    previous_path = ROOT / "outputs/rq2_temporal/history/recall_selection_T10/rq3_results/tables/temporal_evaluation.csv"
    if previous_path.exists():
        previous = pd.read_csv(previous_path)
        columns = ["Recall", "HitRate", "NDCG", "CatalogCoverage"]
        before = previous.loc[previous.K.eq(10)].set_index("Method")[columns]
        after = summary.loc[summary.K.eq(10)].set_index("Method")[columns]
        comparison = before.add_suffix("Before").join(after.add_suffix("After"))
        for column in columns:
            comparison[column + "Delta"] = after[column] - before[column]
        text.extend(["", "## Change from the previous Recall-selected model", "",
                     "Previous T10 and current stability-selected model use the same historical test invoices and recommendation definitions. This is exploratory, not an independent new test.",
                     "", comparison.to_string(float_format=lambda value: f"{value:.8f}")])
    content = "\n".join(line.rstrip() for line in "\n".join(text).splitlines()) + "\n"
    (OUT/'RQ3_RESULTS_SUMMARY.md').write_text(content,encoding="utf-8")


def main():
    from temporal_data_split import SPLIT,MANIFEST,SOURCE
    (OUT/"tables").mkdir(parents=True,exist_ok=True); FIG.mkdir(parents=True,exist_ok=True)
    split_manifest=json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert utils.sha(SPLIT)==split_manifest["split_sha256"] and utils.sha(SOURCE)==split_manifest["source_sha256"]
    assert utils.sha(ROOT/"data/mapping/product_group_map.csv")==split_manifest["mapping_sha256"]
    model_path=ROOT/"outputs/rq2_temporal/models_for_rq3.pkl"
    assert model_path.exists(), "Run notebook 05 to lock and export the refitted model first."
    producer_manifest=json.loads((model_path.parent/"run_manifest.json").read_text(encoding="utf-8"))
    assert producer_manifest["model_sha256"]==utils.sha(model_path)
    model=utils.read(model_path)
    assert model["producer"]=="05_rq2_benchmark_tuning.ipynb" and model["fit_split"]=="train+validation"
    assert model["split_sha256"]==split_manifest["split_sha256"] and model["source_sha256"]==split_manifest["source_sha256"]
    lock=json.loads((model_path.parent/"configuration_lock.json").read_text(encoding="utf-8"))
    assert model["lock"]==lock and lock["test_used_for_selection"] is False
    assert lock["objective"] == PROTOCOL["selection"]
    assert model["graph_sha256"] == utils.graph_hash(model["graph"])
    assert model["graph"].graph["Config"] == lock["configuration"]
    assert model["graph"].graph["Threshold"] == lock["threshold"]
    assert model["graph"].graph["Weight"] == lock["weight"]
    splits=pd.read_csv(SPLIT,dtype={"InvoiceNo":str},parse_dates=["InvoiceDate","InvoiceStart"])
    assert set(model["fit_invoice_ids"])==set(splits.loc[splits.Split.ne("test"),"InvoiceNo"])
    assert set(model["fit_invoice_ids"]).isdisjoint(splits.loc[splits.Split.eq("test"),"InvoiceNo"])
    raw=pd.read_csv(SOURCE,usecols=["InvoiceNo","ProductGroupID"],dtype=str)
    raw=raw[raw.InvoiceNo.isin(splits.loc[splits.Split.eq("test"),"InvoiceNo"])]
    test=raw.drop_duplicates().groupby("InvoiceNo").ProductGroupID.agg(set).to_frame("Items").join(splits.set_index("InvoiceNo")[["InvoiceDate"]]).reset_index()
    train=splits[splits.Split.ne("test")]; train_only=splits[splits.Split.eq("train")]; validation=splits[splits.Split.eq("validation")]
    save_table("temporal_split",splits)
    graph=model["graph"]; counts=model["counts"]; ids=model["ids"]; lookup=model["lookup"]
    freq=dict(zip(ids,map(int,counts["freq"]))); signature=model["model_signature"]
    winner=SimpleNamespace(Config=lock["configuration"],Threshold=lock["threshold"],Weight=lock["weight"])
    cutoff=pd.Timestamp(split_manifest["test_start"]); multi_timestamp_invoices=split_manifest["multi_timestamp_invoices"]
    partition=model["partitions"][ALGORITHM]
    assert set().union(*partition)==set(ids)
    seeds=[r for r in model["seed_statistics"] if r["Algorithm"]==ALGORITHM]
    save_table("consumed_model_seed_results",seeds)
    node_rows,community_rows,member=interpret(graph,partition,ALGORITHM,freq,len(train),lookup)
    for row in community_rows:
        if row["ActiveNodes"] == 0:
            row["InterpretationLabel"] = "Isolated product type"
            row["Note"] = "No retained co-purchase links; not a meaningful active product community"
    nodes=save_table("product_roles",node_rows)
    communities=save_table("community_interpretation",community_rows)
    candidates=save_table("cross_selling_candidates",candidate_rows(graph,counts,ids,member,ALGORITHM,lookup))
    eval_candidates={ALGORITHM:(candidates,member)}
    # Associations above Lift=1 are interpretation candidates, not proof of causal uplift.
    opportunities = candidates.loc[candidates.Lift.gt(1)].sort_values(
        ["Algorithm", "Jaccard", "Confidence", "CoCount", "AnchorID", "CandidateID"],
        ascending=[True,False,False,False,True,True]).groupby("Algorithm",sort=False).head(30)
    save_table("top_cross_selling_opportunities", opportunities)
    plot_opportunities(opportunities)
    selected_rows = []
    for algorithm, (candidate_frame, member) in eval_candidates.items():
        _, rr = recommendation_maps(candidate_frame)
        for anchor, recommendations in rr.items():
            for rank, target in enumerate(recommendations[:10], 1):
                selected_rows.append({"Algorithm":algorithm,"AnchorID":anchor,"AnchorType":lookup[anchor],
                                      "Rank":rank,"CandidateID":target,"CandidateType":lookup[target],
                                      "CandidateCommunity":member[target],"SameCommunity":member[anchor]==member[target]})
    save_table("round_robin_recommendations", selected_rows)
    summary, evaluated = evaluate(test, freq, ids, lookup, eval_candidates, output_dir=OUT)
    plot_results(summary, nodes)
    manifest = {"protocol":PROTOCOL,"signature":signature,"configuration":winner.Config,
                "cutoff":str(cutoff),"invoice_date_rule":"latest line timestamp (invoice completion)",
                "multi_timestamp_invoices":multi_timestamp_invoices,"train_invoices":len(train),"test_invoices":len(test),
                "evaluated_multi_type_invoices":evaluated,"excluded_single_type_invoices":len(test)-evaluated,
                "train_graph":utils.graph_metrics(graph),"source_sha256":split_manifest["source_sha256"],
                "script_sha256":utils.sha(Path(__file__)),"networkx_version":nx.__version__,
                "selection_train_invoices":len(train_only),"validation_invoices":len(validation),
                "split_producer":split_manifest["producer"],"split_sha256":split_manifest["split_sha256"],
                "uses_full_data_rq2_winner":False,"uses_temporal_rq2_model":True,"test_used_for_selection":False,"selection_score":float(lock["stability_score"]),"selection_objective":lock["objective"],
                "rq3_algorithm":ALGORITHM,"algorithm_choice":"Louvain specified for RQ3; configuration inherited from RQ2; not selected using test",
                "model_producer":model["producer"],"utility_sha256":utils.sha(ROOT/"scripts/community_pipeline.py"),"scoring_sha256":scoring_signature(),"model_sha256":utils.sha(model_path),
                "configuration_lock_sha256":utils.sha(model_path.parent/"configuration_lock.json"),
                "fits_in_notebook06":False,"tunes_in_notebook06":False,
                "validation":"PASS"}
    manifest["outputs"] = sorted(str(path.relative_to(ROOT)).replace("\\", "/") for path in
                                 list(FIG.glob("*.png")) + list((OUT / "tables").glob("*.csv")) +
                                 [OUT / "RQ3_RESULTS_SUMMARY.md"])
    utils.write_json(OUT/'protocol_and_validation.json',manifest)
    write_summary(summary, winner, train, test, train_only, validation, cutoff, multi_timestamp_invoices, evaluated)

    print(summary.round(5).to_string(index=False),flush=True)
    print(f"RQ3 complete: {OUT}",flush=True)


if __name__=="__main__":
    main()
