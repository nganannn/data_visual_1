"""PNG figures generated exclusively from RQ2 benchmark results."""
import textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
import networkx as nx
import numpy as np
import pandas as pd

from community_pipeline import (ROOT, OUT, METRICS, THRESHOLDS, context, read,
                           make_graph, community_summaries, table)

COLORS = {"Greedy": "#0072B2", "Louvain": "#D55E00"}
STYLES = {"Greedy": ("o", "-"), "Louvain": ("s", "--")}


def save_paper_figure(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_workflow():
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(11, 6.4))
    ax.set(xlim=(0, 12), ylim=(0, 7)); ax.axis("off")
    def box(x, y, title, detail, color="#EAF2F8", width=3.2):
        ax.add_patch(FancyBboxPatch((x, y), width, 1.05, boxstyle="round,pad=.08",
                                   facecolor=color, edgecolor="#44627A"))
        ax.text(x+width/2, y+.72, title, ha="center", fontsize=10, fontweight="bold")
        ax.text(x+width/2, y+.30, detail, ha="center", fontsize=8)
    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, color="#44627A"))
    box(.2, 5.35, "Raw-data exploration", "Power BI: EDA and data quality")
    box(4.4, 5.35, "Cleaning and type mapping", "Valid purchases; LUNCHBOX, ALARM CLOCK")
    box(8.6, 5.35, "Invoice baskets", "One occurrence per product type")
    arrow((3.5,5.88),(4.3,5.88)); arrow((7.7,5.88),(8.5,5.88))
    box(.2, 3.35, "RQ1: descriptive analysis", "All cleaned invoices; patterns and pairs")
    box(4.4, 3.35, "Chronological split", "Train 60% / validation 20% / test 20%")
    box(8.6, 3.35, "RQ2: train-only networks", "5 thresholds x 3 weights; Greedy / Louvain")
    arrow((10.2,5.25),(6,4.5)); arrow((10.2,5.25),(1.8,4.5))
    arrow((7.7,3.88),(8.5,3.88))
    box(8.6, 1.25, "Validation and configuration lock", "Max-min validation Recall@10", "#FFF0DF")
    box(4.4, 1.25, "Refit locked Louvain", "Train + validation; no test fitting", "#FFF0DF")
    box(.2, 1.25, "RQ3: interpretation and test", "Key types; candidates; frozen recommendations", "#E8F4EA")
    arrow((10.2,3.25),(10.2,2.4)); arrow((8.5,1.78),(7.7,1.78)); arrow((4.3,1.78),(3.5,1.78))
    ax.text(6,.45,"Test invoices are reserved for the final RQ3 evaluation.",ha="center",fontsize=9)
    fig.suptitle("Study workflow: visual exploration to community-based cross-selling",fontsize=13)
    fig.tight_layout()
    return save_paper_figure(fig, ROOT/"outputs/rq2/study_workflow.png")


def plot_algorithm_steps():
    graph = nx.ring_of_cliques(4, 4)
    nx.set_edge_attributes(graph, 1.0, "weight")
    initial = [{n} for n in graph]
    local = next(nx.community.louvain_partitions(graph, weight="weight", resolution=1, seed=42))
    first_merge = list(nx.community.greedy_modularity_communities(graph, weight="weight", cutoff=15))
    greedy = list(nx.community.greedy_modularity_communities(graph, weight="weight"))
    membership = {n:i for i, group in enumerate(local) for n in group}
    aggregate = nx.Graph(); aggregate.add_nodes_from(range(len(local)))
    for a,b,data in graph.edges(data=True):
        u,v=membership[a],membership[b]
        weight=aggregate.get_edge_data(u,v,{}).get("weight",0)+data["weight"]
        aggregate.add_edge(u,v,weight=weight)
    assert np.isclose(graph.size(weight="weight"), aggregate.size(weight="weight"))
    positions=nx.spring_layout(graph,seed=42,weight="weight")
    fig,axes=plt.subplots(2,3,figsize=(10,6.2))
    def draw(ax, partition, title):
        member={n:i for i, group in enumerate(partition) for n in group}
        colors=plt.get_cmap("tab10" if len(partition)<=4 else "tab20")
        nx.draw_networkx(graph,positions,ax=ax,node_color=[colors(member[n]) for n in graph],
                         node_size=160,with_labels=False,edge_color="#9A9A9A",width=.8)
        q=nx.community.modularity(graph,partition,weight="weight",resolution=1)
        ax.set_title(f"{title}\n{len(partition)} communities; Q = {q:.3f}",fontsize=9)
        ax.axis("off")
    draw(axes[0,0],initial,"Louvain: initialize singletons")
    draw(axes[0,1],local,"Move nodes to improve modularity")
    ax=axes[0,2]; pos=nx.circular_layout(aggregate)
    nx.draw_networkx(aggregate,pos,ax=ax,labels={n:f"C{n+1}\ninternal = {aggregate[n][n]['weight']:.0f}" for n in aggregate},
                     node_color=[plt.get_cmap("tab10")(n) for n in aggregate],node_size=1400,font_size=7,width=1.2)
    nx.draw_networkx_edge_labels(aggregate,pos,ax=ax,
        edge_labels={(a,b):int(d["weight"]) for a,b,d in aggregate.edges(data=True)},font_size=8)
    ax.set_title("Aggregate communities into supernodes\nLoops retain internal weight; repeat until no gain",fontsize=9)
    ax.margins(.25);ax.axis("off")
    draw(axes[1,0],initial,"Greedy: initialize singletons")
    draw(axes[1,1],first_merge,"Merge the pair with greatest positive Q gain")
    draw(axes[1,2],greedy,"Repeat merging until no positive Q gain")
    fig.suptitle("How Louvain and Greedy operate (illustrative network, resolution = 1)",fontsize=12)
    fig.tight_layout(rect=(0,0,1,.94))
    return save_paper_figure(fig,ROOT/"outputs/rq2/community_algorithm_steps.png")


def plot_full_network():
    ctx=context()
    selection=pd.read_csv(OUT/"tables/configuration_selection.csv")
    chosen=selection.loc[selection.Selected].iloc[0]
    graph=make_graph(read(OUT/"logs/counts/full.pkl"),int(chosen.Threshold),chosen.Weight)
    result=read(OUT/f"partitions/louvain_{chosen.Config}.pkl")
    partition=result["representative"]
    active={n for n in graph if graph.degree(n)>0}
    groups=sorted([set(group)&active for group in partition if set(group)&active],key=lambda g:(-len(g),min(g)))
    member={n:i for i,group in enumerate(groups) for n in group}
    isolates=sorted(set(graph)-active)
    active_graph=graph.subgraph(sorted(active))
    positions=nx.spring_layout(active_graph,seed=42,weight="weight",iterations=100)
    strengths=dict(graph.degree(weight="weight")); maximum=max(strengths.values())
    fig,(ax,side)=plt.subplots(1,2,figsize=(10,6),gridspec_kw={"width_ratios":[4,1]})
    nx.draw_networkx_edges(active_graph,positions,ax=ax,edge_color="#75818D",width=.2,alpha=.035)
    colors=plt.get_cmap("tab10")
    nx.draw_networkx_nodes(active_graph,positions,ax=ax,nodelist=sorted(active),
        node_size=[8+75*np.sqrt(strengths[n]/maximum) for n in sorted(active)],
        node_color=[colors(member[n]) for n in sorted(active)],edgecolors="white",linewidths=.2)
    if isolates:
        isolated_graph=graph.subgraph(isolates)
        nx.draw_networkx_nodes(isolated_graph,nx.circular_layout(isolated_graph),ax=side,
                              node_size=12,node_color="#AAB2BA")
    side.set_title(f"{len(isolates)} isolated types",fontsize=9)
    from matplotlib.lines import Line2D
    handles=[Line2D([0],[0],marker="o",linestyle="",color=colors(i),label=f"C{i+1}: {len(group)} types") for i,group in enumerate(groups)]
    ax.legend(handles=handles,loc="upper left",fontsize=8,framealpha=.85)
    ax.set_title(f"All {graph.number_of_edges():,} edges; node size = weighted strength",fontsize=10)
    ax.axis("off");side.axis("off")
    fig.suptitle(f"Complete train network: Louvain, T = {int(chosen.Threshold)}, {chosen.Weight}\n"
                 f"{len(ctx['ids'])} product types; Q = {result['representative_metrics']['Modularity']:.5f}",fontsize=12)
    fig.tight_layout(rect=(0,0,1,.92))
    return save_paper_figure(fig,ROOT/"outputs/rq2/full_louvain_network.png")


def plot_grouping_examples():
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    data=pd.read_csv(ROOT/"data/processed/data_grp_mau.csv",dtype={"StockCode":str},
                     usecols=["StockCode","Description","ProductGroup"])
    fig,axes=plt.subplots(2,1,figsize=(9,5.3))
    for ax,group in zip(axes,["LUNCHBOX","ALARM CLOCK"]):
        examples=data.loc[data.ProductGroup.eq(group)].drop_duplicates("StockCode").sort_values("StockCode").head(3)
        ax.set(xlim=(0,10),ylim=(0,3));ax.axis("off")
        for y,row in zip([2.3,1.4,.5],examples.itertuples(index=False)):
            ax.text(.1,y,f"{row.StockCode}: {row.Description}",fontsize=9,va="center")
            ax.add_patch(FancyArrowPatch((5.4,y),(6.55,1.4),arrowstyle="-|>",mutation_scale=12,color="#64748B"))
        ax.add_patch(FancyBboxPatch((6.6,.9),3,1,boxstyle="round,pad=.12",facecolor="#EAF2F8",edgecolor="#44627A"))
        ax.text(8.1,1.4,group,ha="center",va="center",fontsize=12,fontweight="bold")
    fig.suptitle("From product variants to functional product types",fontsize=13)
    fig.tight_layout(rect=(0,0,1,.94))
    return save_paper_figure(fig,ROOT/"outputs/rq1/product_grouping_examples.png")


def generate(metrics, selection, records, winner, sensitivity):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8,
        "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
    n_nodes = len(context()["ids"])
    cid = winner.Config
    selected_text = f"T={int(winner.Threshold)}, {winner.Weight}"
    selected = metrics.loc[metrics.Config.eq(cid)].set_index("Algorithm")
    sd_note = "Error bars show standard deviation, not confidence intervals."

    def save(fig, stem):
        fig.tight_layout(pad=0.8)
        save_paper_figure(fig, ROOT / "outputs/rq2" / f"{stem}.png")

    def rows(weight, algorithm):
        return metrics.loc[metrics.Weight.eq(weight) & metrics.Algorithm.eq(algorithm)].set_index("Threshold").reindex(THRESHOLDS)

    def mark(ax, weight, y):
        if weight == winner.Weight:
            ax.scatter([int(winner.Threshold)], [y], marker="*", s=85, facecolors="none", edgecolors="black", linewidths=1, zorder=8)

    def panels():
        return plt.subplots(1, 3, figsize=(7.16, 2.65))

    def finish_panels(axes, ylabel, shared=False):
        for weight, ax in zip(METRICS, axes):
            ax.set(title=weight, xlabel="CoCount threshold T")
            ax.set_xticks(THRESHOLDS, labels=THRESHOLDS)
            ax.grid(axis="y", alpha=0.18, linewidth=0.5)
        axes[0].set_ylabel(ylabel)
        axes[0].legend(loc="best")

    x = np.asarray(THRESHOLDS)
    fig, axes = panels()
    for weight, ax in zip(METRICS, axes):
        for algo in ["Greedy", "Louvain"]:
            d = rows(weight, algo)
            marker, style = STYLES[algo]
            ax.plot(x, d.Modularity, marker=marker, linestyle=style, color=COLORS[algo], markersize=3, linewidth=1, label=algo)
            if weight == winner.Weight:
                mark(ax, weight, d.loc[int(winner.Threshold), "Modularity"])
    finish_panels(axes, "Weighted modularity Q")
    save(fig, "01_modularity_comparison")

    limits = [metrics.DataARI.min() - metrics.DataARISD.max(), metrics.DataARI.max() + metrics.DataARISD.max()]
    low, high = min(-0.02, limits[0] - .03), max(1.02, limits[1] + .03)
    fig, axes = panels()
    for weight, ax in zip(METRICS, axes):
        for algo in ["Greedy", "Louvain"]:
            d = rows(weight, algo)
            marker, style = STYLES[algo]
            ax.errorbar(x, d.DataARI, yerr=d.DataARISD, marker=marker, linestyle=style, color=COLORS[algo], markersize=3, linewidth=1, capsize=2, label=algo)
            if weight == winner.Weight:
                mark(ax, weight, d.loc[int(winner.Threshold), "DataARI"])
        ax.set_ylim(low, high)
    finish_panels(axes, f"Data ARI (all {n_nodes} train nodes)")
    save(fig, "02_data_stability_comparison")

    fig, axes = panels()
    for weight, ax in zip(METRICS, axes):
        d = rows(weight, "Louvain")
        ax.errorbar(x, d.SeedARI, yerr=d.SeedARISD, color=COLORS["Louvain"], marker="s", linestyle="--", markersize=3, capsize=2, linewidth=1, label="Louvain")
        ax.set_ylim(min(-.02, float((metrics.SeedARI - metrics.SeedARISD).min()) - .03), max(1.02, float((metrics.SeedARI + metrics.SeedARISD).max()) + .03))
        if weight == winner.Weight:
            mark(ax, weight, d.loc[int(winner.Threshold), "SeedARI"])
    finish_panels(axes, "Pairwise seed ARI")
    save(fig, "03_louvain_seed_stability")

    def matrix(df, value):
        return df.pivot(index="Weight", columns="Threshold", values=value).reindex(index=METRICS, columns=THRESHOLDS).to_numpy(dtype=float)

    def heat(ax, values, title, norm=None, cmap="viridis", fmt=".3f", selected_cell=True):
        image = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, norm=norm, aspect="auto")
        ax.set_xticks(range(5), labels=THRESHOLDS)
        ax.set_yticks(range(3), labels=METRICS)
        ax.set(xlabel="CoCount threshold T", title=title)
        for i in range(3):
            for j in range(5):
                v = values[i, j]
                rgba = image.cmap(image.norm(v)) if np.isfinite(v) else (1, 1, 1, 1)
                luminance = .2126 * rgba[0] + .7152 * rgba[1] + .0722 * rgba[2]
                color = "white" if luminance < .48 else "black"
                ax.text(j, i, "N/A" if not np.isfinite(v) else format(v, fmt), ha="center", va="center", fontsize=7, color=color)
        if selected_cell:
            box = (THRESHOLDS.index(int(winner.Threshold)) - .48, METRICS.index(winner.Weight) - .48)
            ax.add_patch(Rectangle(box, .96, .96, fill=False, edgecolor="white", linewidth=3))
            ax.add_patch(Rectangle(box, .96, .96, fill=False, edgecolor="black", linewidth=1.3))
        return image

    score_values = matrix(selection, "ValidationScore")
    # Non-evaluable observations remain N/A; descriptive degenerate scores are retained in CSV.
    eligible_values = matrix(selection.assign(ValidationScore=selection.ValidationScore.where(selection.EvaluableNondegenerate)), "ValidationScore")
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    image = heat(ax, eligible_values, "Validation configuration selection")
    fig.colorbar(image, ax=ax, label="Minimum validation Recall@10")
    save(fig, "04_configuration_selection_heatmap")

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    info = []
    for algo in ["Greedy", "Louvain"]:
        sizes = sorted(map(len, records[(cid, algo)]["representative"]), reverse=True)
        marker, style = STYLES[algo]
        ax.plot(np.arange(1, len(sizes) + 1), sizes, marker=marker, linestyle=style, color=COLORS[algo], markersize=3, linewidth=1, label=algo)
        info.append(f"{algo}: k={len(sizes)}, max={max(sizes)}, singletons={sizes.count(1)}")
    ax.set(yscale="log", xlabel="Community rank (sorted separately)", ylabel="Community size", title="Community sizes at shared selection")
    ax.legend()
    fig.text(.02, -.025, "\n".join(info), fontsize=6.5)
    save(fig, "05_community_size_comparison")

    fig, axes = plt.subplots(3, 3, figsize=(7.16, 5.8))
    for j, weight in enumerate(METRICS):
        for i, (column, label) in enumerate([("LargestCommunityShare", f"Largest community / {n_nodes}"), ("SingletonShare", f"Singleton nodes / {n_nodes}"), ("ActiveCoverage", f"Active nodes / {n_nodes}")]):
            ax = axes[i, j]
            for algo in ["Greedy", "Louvain"]:
                d = rows(weight, algo)
                marker, style = STYLES[algo]
                ax.plot(x, d[column], marker=marker, linestyle=style, color=COLORS[algo], markersize=2.5, linewidth=.9, label=algo)
            ax.set_ylim(0, 1.03)
            ax.set_xticks(x, labels=THRESHOLDS)
            if i == 0:
                ax.set_title(weight)
            if j == 0:
                ax.set_ylabel(label)
            if i == 2:
                ax.set_xlabel("CoCount threshold T")
    axes[0, 0].legend()
    save(fig, "06_community_structure_metrics")

    greedy_q = metrics.loc[metrics.Algorithm.eq("Greedy"), ["Config", "Modularity"]].rename(columns={"Modularity": "GreedyQ"})
    differences = metrics.loc[metrics.Algorithm.eq("Louvain")].merge(greedy_q, on="Config", validate="one_to_one")
    differences["DeltaQ"] = differences.Modularity - differences.GreedyQ
    difference_values = matrix(differences, "DeltaQ")
    maximum = max(float(np.nanmax(np.abs(difference_values))), 1e-6)
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    image = heat(ax, difference_values, "Louvain minus Greedy modularity", norm=TwoSlopeNorm(vmin=-maximum, vcenter=0, vmax=maximum), cmap="RdBu_r", fmt="+.4f")
    fig.colorbar(image, ax=ax, label="Within-graph difference in Q")
    save(fig, "07_modularity_difference")

    arrays = [matrix(metrics.loc[metrics.Algorithm.eq("Greedy")], "DataARI"), matrix(metrics.loc[metrics.Algorithm.eq("Louvain")], "DataARI"), matrix(metrics.loc[metrics.Algorithm.eq("Louvain")], "SeedARI")]
    vmin = min(0.0, float(np.nanmin(arrays)))
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.4))
    norm = plt.Normalize(vmin=vmin, vmax=1)
    for ax, values, title in zip(axes, arrays, ["Greedy data ARI", "Louvain data ARI", "Louvain seed ARI"]):
        image = heat(ax, values, title, norm=norm, fmt=".2f")
    fig.colorbar(image, ax=axes[-1], label="Mean ARI", fraction=.08)
    save(fig, "08_stability_heatmaps")

    sd = pd.DataFrame(sensitivity["rows"]).set_index("Algorithm").loc[["Greedy", "Louvain"]]
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.5))
    algos = ["Greedy", "Louvain"]
    axes[0, 0].bar(algos, sd.ARI, color=[COLORS[a] for a in algos])
    axes[0, 0].set(title="Original vs. filtered partition", ylabel="ARI (all original nodes)", ylim=(min(0, sd.ARI.min() - .05), 1.05))
    axes[0, 1].bar(algos, sd.DeltaModularity, color=[COLORS[a] for a in algos])
    axes[0, 1].axhline(0, color="black", linewidth=.6)
    axes[0, 1].set(title="Change in modularity", ylabel="Q filtered minus Q original")
    for ax, before, after, title, ylabel in [(axes[1, 0], "CommunitiesBefore", "CommunitiesAfter", "Community count", "Number of communities"), (axes[1, 1], "CoverageBefore", "CoverageAfter", "Active-node coverage", f"Active nodes / {n_nodes}")]:
        xx = np.arange(2)
        ax.bar(xx - .18, sd[before], width=.36, color="#666666", label="Original")
        ax.bar(xx + .18, sd[after], width=.36, color="#BDBDBD", hatch="//", edgecolor="black", linewidth=.4, label="Without >100-type invoices")
        ax.set_xticks(xx, labels=algos)
        ax.set(title=title, ylabel=ylabel)
    handles, labels_legend = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels_legend, loc="lower center", bbox_to_anchor=(.5, -.035), ncol=2, frameon=False, fontsize=6.5)
    save(fig, "09_large_basket_sensitivity")

    g = make_graph(read(OUT / "logs/counts/full.pkl"), int(winner.Threshold), winner.Weight)
    strength = dict(g.degree(weight="weight"))
    visible_nodes = sorted(g, key=lambda n: (-strength[n], n))[:40]
    induced = g.subgraph(visible_nodes)
    edges = sorted(induced.edges(data=True), key=lambda e: (-e[2]["weight"], min(e[0], e[1]), max(e[0], e[1])))[:100]
    visible = nx.Graph()
    visible.add_nodes_from(visible_nodes)
    visible.add_edges_from(edges)
    components = sorted(nx.connected_components(visible), key=lambda c: (-len(c), min(c)))
    positions = {}
    for index, nodes in enumerate(components):
        component = visible.subgraph(sorted(nodes))
        if index == 0:
            local = nx.spring_layout(component, seed=42, weight=None, k=.65, iterations=300)
            positions.update({n: np.asarray(pos) for n, pos in local.items()})
        else:
            center = np.array([1.5 + .45 * ((index - 1) % 3), 1.0 - .6 * ((index - 1) // 3)])
            local = nx.circular_layout(component, scale=.12) if len(nodes) > 1 else {next(iter(nodes)): np.zeros(2)}
            positions.update({n: center + pos for n, pos in local.items()})
    maximum_strength = max(strength[n] for n in visible_nodes)
    node_sizes = [12 + 65 * np.sqrt(strength[n] / maximum_strength) for n in visible_nodes]
    max_edge_weight = max((d["weight"] for _, _, d in visible.edges(data=True)), default=1)
    widths = [.2 + 1.2 * np.sqrt(d["weight"] / max_edge_weight) for _, _, d in visible.edges(data=True)]
    labels = {n: str(i) for i, n in enumerate(visible_nodes[:6], 1)}
    table("network_visualization_nodes", [{"Config": cid, "ProductGroupID": n, "ProductGroup": context()["lookup"][n], "FullGraphWeightedDegree": strength[n], "X": float(positions[n][0]), "Y": float(positions[n][1])} for n in visible_nodes])
    table("network_visualization_edges", [{"Config": cid, "A": a, "B": b, "Weight": d["weight"]} for a, b, d in visible.edges(data=True)])
    for algo in ["Greedy", "Louvain"]:
        membership = {n: i for i, c in enumerate(records[(cid, algo)]["representative"]) for n in c}
        fig, (ax, legend_ax) = plt.subplots(1, 2, figsize=(7.16, 4.5), gridspec_kw={"width_ratios": [3.2, 1]})
        nx.draw_networkx_edges(visible, positions, ax=ax, width=widths, edge_color="#999999", alpha=.45)
        palette = plt.get_cmap("tab20")
        nx.draw_networkx_nodes(visible, positions, nodelist=visible_nodes, node_size=node_sizes, node_color=[palette(membership[n] % 20) for n in visible_nodes], edgecolors="black", linewidths=.3, ax=ax)
        nx.draw_networkx_labels(visible, positions, labels=labels, font_size=5.5, ax=ax)
        ax.set_title(f"{algo}: 40-node, {visible.number_of_edges()}-edge visualization subset")
        ax.set_axis_off()
        legend_ax.set_axis_off()
        label_text = ["Labelled product types"]
        for i, node in enumerate(visible_nodes[:6], 1):
            label_text.append(textwrap.fill(f"{i}. {context()['lookup'][node]}", width=19, subsequent_indent="   "))
        legend_ax.text(0, 1, "\n\n".join(label_text), transform=legend_ax.transAxes, va="top", fontsize=6.5)
        from matplotlib.lines import Line2D
        handles = [Line2D([0], [0], marker="o", linestyle="", markerfacecolor=palette(i % 20), markeredgecolor="black", markersize=4, label=f"C{i+1}") for i in sorted({membership[n] for n in visible_nodes})]
        legend_ax.legend(handles=handles, title="Community ID", loc="lower left", frameon=False, fontsize=6.5, title_fontsize=6.5)
        save(fig, f"10_representative_community_network_{algo.lower()}")

    cs = community_summaries(g, records, cid)
    for algo in ["Greedy", "Louvain"]:
        data = cs.loc[cs.Algorithm.eq(algo)].sort_values(["Size", "Community"], ascending=[False, True])
        shown = data.head(10).copy()
        shown["Label"] = shown.Community.map(lambda i:f"C{i}")
        if len(data) > 10:
            rest = data.iloc[10:]
            extra = {column: rest[column].sum() for column in ["Size", "InternalEdgeWeight", "ExternalIncidentWeight"]}
            extra["Label"] = f"Other ({len(rest)})"
            shown = pd.concat([shown, pd.DataFrame([extra])], ignore_index=True)
        fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.8))
        for ax, column, label in zip(axes, ["Size", "InternalEdgeWeight", "ExternalIncidentWeight"], ["Product types", "Internal edge-weight total", "External incident-weight total"]):
            ax.barh(shown.Label.iloc[::-1], shown[column].iloc[::-1], color=COLORS[algo])
            ax.set_xlabel(label)
        fig.suptitle(f"{algo} community structure at shared selection")
        save(fig, f"11_community_summary_{algo.lower()}")

    fig, axes = panels()
    for weight, ax in zip(METRICS, axes):
        for algo in ["Greedy", "Louvain"]:
            d = rows(weight, algo)
            ax.scatter(d.Modularity, d.DataARI, marker=STYLES[algo][0], color=COLORS[algo], s=22, label=algo)
            if weight == winner.Weight:
                row = d.loc[int(winner.Threshold)]
                ax.scatter([row.Modularity], [row.DataARI], marker="*", s=95, facecolors="none", edgecolors="black", linewidths=.9)
                ax.annotate(f"T={int(winner.Threshold)}", (row.Modularity, row.DataARI), xytext=(3, -10), textcoords="offset points", fontsize=6)
        ax.set(title=weight, xlabel="Weighted modularity Q", ylim=(min(-.02, float(metrics.DataARI.min()) - .05), 1.02))
        ax.grid(alpha=.15)
    axes[0].set_ylabel("Mean data ARI")
    axes[0].legend()
    save(fig, "12_modularity_vs_stability")
