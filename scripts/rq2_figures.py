"""PNG figures generated exclusively from RQ2 benchmark results."""
from pathlib import Path
import textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
import networkx as nx
import numpy as np
import pandas as pd

from rq2_benchmark import (ROOT, OUT, METRICS, THRESHOLDS, PROTOCOL, context, read,
                           make_graph, community_summaries, table)

COLORS = {"Greedy": "#0072B2", "Louvain": "#D55E00"}
STYLES = {"Greedy": ("o", "-"), "Louvain": ("s", "--")}


def generate(metrics, selection, records, winner, sensitivity):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8,
        "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
    gallery = []
    cid = winner.Config
    selected_text = f"T={int(winner.Threshold)}, {winner.Weight}"
    selected = metrics.loc[metrics.Config.eq(cid)].set_index("Algorithm")
    sd_note = "Error bars show standard deviation, not confidence intervals."

    def save(fig, stem, category, question, result, caption, priority="useful", layout="double_column"):
        fig.tight_layout(pad=0.8)
        figure_dir = ROOT / "outputs/rq2"
        figure_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(figure_dir / f"historical_full_data_{stem}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        gallery.append(dict(stem=stem, category=category, question=question, result=result,
                            caption=caption, priority=priority, layout=layout))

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
    save(fig, "01_modularity_comparison", "Algorithm quality", "How does modularity vary with T on the same weighted graph?",
         f"Shared selection: {selected_text}; compare algorithms only within each panel.",
         "Weighted modularity of Greedy and ARI-medoid Louvain partitions at gamma=1. Stars mark the shared selected configuration; modularity is not directly comparable across weighting schemes.", "essential")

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
    finish_panels(axes, "Data ARI (all 594 nodes)")
    save(fig, "02_data_stability_comparison", "Stability", "Which configurations resist invoice subsampling?",
         "Ten identical 80% invoice samples are used for both algorithms and all configurations.",
         f"Mean ARI against full-data reference partitions over ten invoice subsamples. {sd_note} The same 594-node universe is used in every comparison.", "essential")

    fig, axes = panels()
    for weight, ax in zip(METRICS, axes):
        d = rows(weight, "Louvain")
        ax.errorbar(x, d.SeedARI, yerr=d.SeedARISD, color=COLORS["Louvain"], marker="s", linestyle="--", markersize=3, capsize=2, linewidth=1, label="Louvain")
        ax.set_ylim(min(-.02, float((metrics.SeedARI - metrics.SeedARISD).min()) - .03), max(1.02, float((metrics.SeedARI + metrics.SeedARISD).max()) + .03))
        if weight == winner.Weight:
            mark(ax, weight, d.loc[int(winner.Threshold), "SeedARI"])
    finish_panels(axes, "Pairwise seed ARI")
    save(fig, "03_louvain_seed_stability", "Stability", "How sensitive is Louvain to initialization?",
         "Each point summarizes 190 ARIs across 20 seeds; pairs share runs and are not independent.",
         f"Mean and standard deviation of pairwise ARI across twenty Louvain seeds. {sd_note} A high value can also reflect a degenerate partition; selection eligibility is documented separately.")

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

    score_values = matrix(selection, "S")
    # Non-evaluable observations remain N/A; descriptive degenerate scores are retained in CSV.
    eligible_values = matrix(selection.assign(S=selection.S.where(selection.EvaluableNondegenerate)), "S")
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    image = heat(ax, eligible_values, "Shared configuration stability")
    fig.colorbar(image, ax=ax, label="S = minimum of three mean ARIs")
    save(fig, "04_configuration_selection_heatmap", "Configuration selection", "Which shared graph maximizes conservative stability?",
         f"Selected {selected_text}, S={winner.S:.4f}; no rounding is used for selection.",
         "Minimum of Greedy data ARI, Louvain data ARI and Louvain seed ARI for each configuration. The outlined cell is selected by the predetermined ordering. N/A marks non-evaluable or degenerate configurations.", "essential", "single_column")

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
    save(fig, "05_community_size_comparison", "Community structure", "How do the two partitions distribute product types?",
         "; ".join(info),
         f"Community sizes at {selected_text}, sorted separately for each algorithm. All nodes, including isolated singleton communities, are included; the vertical axis is logarithmic.", "essential", "single_column")

    fig, axes = plt.subplots(3, 3, figsize=(7.16, 5.8))
    for j, weight in enumerate(METRICS):
        for i, (column, label) in enumerate([("LargestCommunityShare", "Largest community / 594"), ("SingletonShare", "Singleton nodes / 594"), ("ActiveCoverage", "Active nodes / 594")]):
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
    save(fig, "06_community_structure_metrics", "Community structure", "How do filtering and algorithm choice change partition structure?",
         "Every share in this plot uses 594 original nodes as denominator; isolates remain included.",
         "Largest-community node share, singleton-node share and active-node coverage across all configurations. All denominators are the original 594 nodes; isolated nodes are reported separately in the tables. No structural share is an acceptance threshold.")

    greedy_q = metrics.loc[metrics.Algorithm.eq("Greedy"), ["Config", "Modularity"]].rename(columns={"Modularity": "GreedyQ"})
    differences = metrics.loc[metrics.Algorithm.eq("Louvain")].merge(greedy_q, on="Config", validate="one_to_one")
    differences["DeltaQ"] = differences.Modularity - differences.GreedyQ
    difference_values = matrix(differences, "DeltaQ")
    maximum = max(float(np.nanmax(np.abs(difference_values))), 1e-6)
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    image = heat(ax, difference_values, "Louvain minus Greedy modularity", norm=TwoSlopeNorm(vmin=-maximum, vcenter=0, vmax=maximum), cmap="RdBu_r", fmt="+.4f")
    fig.colorbar(image, ax=ax, label="Within-graph difference in Q")
    save(fig, "07_modularity_difference", "Algorithm quality", "Where does the Louvain medoid have higher or lower modularity?",
         f"Delta Q at selection = {float(differences.loc[differences.Config.eq(cid), 'DeltaQ'].iloc[0]):+.5f}.",
         "Weighted modularity difference between ARI-medoid Louvain and Greedy on exactly the same graph. Positive values favor Louvain in modularity only; they do not establish overall superiority.", layout="single_column")

    arrays = [matrix(metrics.loc[metrics.Algorithm.eq("Greedy")], "DataARI"), matrix(metrics.loc[metrics.Algorithm.eq("Louvain")], "DataARI"), matrix(metrics.loc[metrics.Algorithm.eq("Louvain")], "SeedARI")]
    vmin = min(0.0, float(np.nanmin(arrays)))
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.4))
    norm = plt.Normalize(vmin=vmin, vmax=1)
    for ax, values, title in zip(axes, arrays, ["Greedy data ARI", "Louvain data ARI", "Louvain seed ARI"]):
        image = heat(ax, values, title, norm=norm, fmt=".2f")
    fig.colorbar(image, ax=axes[-1], label="Mean ARI", fraction=.08)
    save(fig, "08_stability_heatmaps", "Stability", "Which source of instability limits the selected score?",
         "Aligned heatmaps use the same color scale and node universe.",
         "Mean Greedy data ARI, Louvain data ARI and Louvain seed ARI. All heatmaps share one color scale; outlined cells identify the shared selected configuration. Cell labels are rounded to two decimals for readability; selection uses full-precision CSV values.")

    sd = pd.DataFrame(sensitivity["rows"]).set_index("Algorithm").loc[["Greedy", "Louvain"]]
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.5))
    algos = ["Greedy", "Louvain"]
    axes[0, 0].bar(algos, sd.ARI, color=[COLORS[a] for a in algos])
    axes[0, 0].set(title="Original vs. filtered partition", ylabel="ARI (all original nodes)", ylim=(min(0, sd.ARI.min() - .05), 1.05))
    axes[0, 1].bar(algos, sd.DeltaModularity, color=[COLORS[a] for a in algos])
    axes[0, 1].axhline(0, color="black", linewidth=.6)
    axes[0, 1].set(title="Change in modularity", ylabel="Q filtered minus Q original")
    for ax, before, after, title, ylabel in [(axes[1, 0], "CommunitiesBefore", "CommunitiesAfter", "Community count", "Number of communities"), (axes[1, 1], "CoverageBefore", "CoverageAfter", "Active-node coverage", "Active nodes / 594")]:
        xx = np.arange(2)
        ax.bar(xx - .18, sd[before], width=.36, color="#666666", label="Original")
        ax.bar(xx + .18, sd[after], width=.36, color="#BDBDBD", hatch="//", edgecolor="black", linewidth=.4, label="Without >100-type invoices")
        ax.set_xticks(xx, labels=algos)
        ax.set(title=title, ylabel=ylabel)
    handles, labels_legend = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels_legend, loc="lower center", bbox_to_anchor=(.5, -.035), ncol=2, frameon=False, fontsize=6.5)
    save(fig, "09_large_basket_sensitivity", "Sensitivity analysis", "How much do large invoices influence the selected partitions?",
         f"Removed {context()['large_removed']} invoices ({context()['large_removed_share']:.2%}); their share of unthresholded pair occurrences is {context()['large_pair_occurrences']/context()['full_pair_occurrences']:.2%}.",
         f"Sensitivity at fixed {selected_text} after excluding invoices with more than 100 product types. Frequencies and weights are recomputed; all 594 nodes are retained. Louvain uses an ARI medoid over twenty seeds before and after exclusion. Q changes compare different graphs and are descriptive, not an improvement claim.", "essential")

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
        save(fig, f"10_representative_community_network_{algo.lower()}", "Community structure", "What does a readable subset of the selected graph look like?",
             "Same 40 highest-strength nodes, top 100 induced edges and deterministic component-aware layout (seed 42) for both algorithms.",
             f"{algo} communities on a visualization subset of {selected_text}: forty nodes with greatest full-graph weighted degree and up to one hundred highest-weight induced edges. Node area follows a square-root-scaled weighted degree; edge width follows square-root-scaled weight. The largest displayed component uses unweighted spring layout with seed 42; smaller components are placed in a deterministic grid. Numeric labels identify six product types in the adjacent key. Both algorithm views use identical nodes, edges and positions. Colors identify algorithm-specific community IDs, not matching semantic labels. This subset is not the complete network.", "optional")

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
        save(fig, f"11_community_summary_{algo.lower()}", "Community structure", "Which selected communities are large, internally strong or externally connected?",
             f"Full table contains {len(data)} communities; the plot shows the ten largest and an aggregate remainder when needed.",
             f"Size, internal edge-weight totals and external incident-weight totals of {algo} communities at {selected_text}. Internal edges are counted once; external edges contribute once to each endpoint community. Remaining communities are aggregated only for display.")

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
    save(fig, "12_modularity_vs_stability", "Algorithm quality", "Is higher modularity accompanied by greater data stability?",
         "Each point is one threshold–algorithm combination; Q comparisons remain within the same weighting panel.",
         "Weighted modularity versus mean resampling ARI across all configurations. Marker shapes distinguish algorithms; stars mark the shared configuration. The metrics measure different properties and are not equivalent.")

    # Single-column variants of the first two comparisons use vertically stacked panels.
    for number, value, error, ylabel in [(1, "Modularity", None, "Weighted modularity Q"), (2, "DataARI", "DataARISD", "Mean data ARI")]:
        fig, axes = plt.subplots(3, 1, figsize=(3.5, 5.1), sharex=True)
        for weight, ax in zip(METRICS, axes):
            for algo in ["Greedy", "Louvain"]:
                d = rows(weight, algo)
                ax.errorbar(x, d[value], yerr=d[error] if error else None, marker=STYLES[algo][0], linestyle=STYLES[algo][1], color=COLORS[algo], markersize=3, linewidth=.9, capsize=2, label=algo)
                if weight == winner.Weight:
                    mark(ax, weight, d.loc[int(winner.Threshold), value])
            ax.set(title=weight, ylabel=ylabel)
            if error:
                ax.set_ylim(low, high)
        axes[-1].set_xticks(x, labels=THRESHOLDS)
        axes[-1].set_xlabel("CoCount threshold T")
        axes[0].legend()
        stem = f"{number:02d}_{'modularity' if number == 1 else 'data_stability'}_comparison_single_column"
        save(fig, stem, "Algorithm quality" if number == 1 else "Stability", "Single-column layout variant", "Same numerical observations as the double-column version.",
             "Single-column layout of the corresponding matched modularity or data-stability comparison. Use the same definitions as the main comparison.", "optional", "single_column")

    write_summary(metrics, selection, winner, sensitivity)


def write_summary(metrics, selection, winner, sensitivity):
    ctx = context()
    summary = ["# RQ2 benchmark results", "", "## Protocol", "",
        "15 graphs: T={1,2,5,10,20} × {CoCount,Jaccard,Lift}; gamma=1. CoCount alone determines filtering. All 594 nodes remain. Same graph digests and the same ten 80% invoice samples are verified across algorithms.",
        "Louvain: twenty seeds and 190 pairwise seed ARIs per graph; representative is the ARI medoid with smallest-seed tie breaking. Subsample Louvain uses the corresponding full-data medoid seed, fixed within a configuration. Greedy is deterministic under canonical insertion order.",
        "", "## Dataset", "", f"{len(ctx['invoices']):,} invoices, {len(ctx['ids'])} product types, {ctx['rows']:,} valid transaction rows. No discrepancy with the expected counts.",
        "", "## Selection", "", f"**Selected shared graph: {winner.Config}; S={winner.S:.8f}.**",
        "Selection maximizes the unrounded minimum of the two mean data ARIs and Louvain mean seed ARI. Ties prefer higher active coverage, higher minimum representative modularity on the same graph, lower T and weight order CoCount/Jaccard/Lift.",
        "Non-degeneracy excludes zero-weight graphs, a single active community and all-active-singleton partitions for either reference. No 80%/20% structural filters or Q cutoffs are used.",
        "", "## All configurations", "",
        "| Config | Coverage | Greedy Q | Louvain medoid Q | Greedy data ARI | Louvain data ARI | Louvain seed ARI | S | Selected |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in selection.itertuples(index=False):
        d = metrics.loc[metrics.Config.eq(r.Config)].set_index("Algorithm")
        if set(d.index) != {"Greedy", "Louvain"} or not d.Status.eq("PASS").all():
            summary.append(f"| {r.Config} | {r.ActiveCoverage:.4f} | N/A | N/A | N/A | N/A | N/A | N/A | No: failed |")
            continue
        a, b = d.loc["Greedy"], d.loc["Louvain"]
        summary.append(f"| {r.Config} | {r.ActiveCoverage:.4f} | {a.Modularity:.5f} | {b.Modularity:.5f} | {a.DataARI:.5f} | {b.DataARI:.5f} | {b.SeedARI:.5f} | {r.S:.5f} | {'Yes' if r.Selected else 'No'} |")
    summary += ["", "## Selected-graph comparison", ""]
    selected = metrics.loc[metrics.Config.eq(winner.Config)].set_index("Algorithm")
    for algo in ["Greedy", "Louvain"]:
        r = selected.loc[algo]
        summary.append(f"- {algo}: Q={r.Modularity:.6f}; data ARI={r.DataARI:.6f} ± {r.DataARISD:.6f}; {int(r.Communities)} communities, largest={int(r.LargestCommunitySize)}, singleton nodes={int(r.SingletonCount)} (including {int(r.Isolates)} isolates).")
    summary += [f"- Louvain seed ARI={selected.loc['Louvain','SeedARI']:.6f} ± {selected.loc['Louvain','SeedARISD']:.6f}. Standard deviations are descriptive, not confidence intervals.",
        f"- Maximum absolute difference between all-node S and active-only diagnostic S across configurations: {float((selection.S - selection.ActiveNodeS).abs().max()):.6f}. ActiveNodeS is reported in configuration_selection.csv and is not used to select the shared configuration.",
        "", "## Large-basket sensitivity", "",
        f"Removed {ctx['large_removed']} invoices ({ctx['large_removed_share']:.4%}); they contribute {ctx['large_pair_occurrences']:,}/{ctx['full_pair_occurrences']:,} unthresholded pair occurrences ({ctx['large_pair_occurrences']/ctx['full_pair_occurrences']:.4%}). This counts occurrences, not unique edges."]
    for r in sensitivity["rows"]:
        summary.append(f"- {r['Algorithm']}: edges {r['EdgesBefore']:,}→{r['EdgesAfter']:,}; coverage {r['CoverageBefore']:.4f}→{r['CoverageAfter']:.4f}; Q {r['ModularityBefore']:.5f}→{r['ModularityAfter']:.5f}; communities {r['CommunitiesBefore']}→{r['CommunitiesAfter']}; original-versus-filtered ARI={r['ARI']:.5f}.")
    summary += ["", "## Denominators and interpretation", "",
        "LargestCommunityShare and SingletonShare divide node counts by 594 original nodes. SingletonShare is the fraction of nodes in one-node communities, including isolates. LargestActiveCommunityShare and ActiveSingletonShare divide by active nodes in that configuration; isolates are reported separately. Community counts include isolated-node communities.",
        "Primary ARI uses all 594 original nodes. Additional active-only ARIs use the fixed full-configuration active-node set for every sample; nodes becoming isolated in a sample remain in that comparison. ActiveNodeS in the selection table is a diagnostic, not the selection objective.",
        "", "## Limitations", "",
        "The score selects stability under the stated protocol, not maximum modularity, ground-truth accuracy or commercial utility. Modularity is compared only on the same graph. Ten overlapping training subsamples are used for selection, with no independent holdout. Pairwise seed ARIs share partitions and are dependent. A fixed Louvain sample seed reduces but does not eliminate interactions between initialization and data perturbation. The medoid is not necessarily the seed with highest Q. Greedy and Louvain are heuristics; neither guarantees global optimality.",
        "Product labels are inherited from the mapping; UNRESOLVED labels remain in all computations. Weighted strength and modularity can be sensitive to rare products, especially with Lift. Main preprocessing, taxonomy, RQ1 and previous benchmark outputs were not modified. Matching full-data T=1 runs may be reused only after source-hash and modularity checks; RunOrigin records provenance. RuntimeSeconds is elapsed time, with different concurrency and historical timing for reused runs; it is not a controlled speed comparison. No RQ3 evaluation is implemented.",
        "", "## Reproduction", "", "```powershell", "python scripts/rq2_benchmark.py --stage all --workers 4", "```", "",
        "Notebook 05 contains the fixed Greedy baseline; notebook 06 contains fixed-seed Louvain detection. Notebook 07 runs configuration search, stability, shared selection, comparison and PNG figures in outputs/rq2. Protocol, software versions, source hashes, exact subsample invoice IDs and failure logs are under logs/. Partitions, including all seeds and samples, are under partitions/."]
    (OUT / "RQ2_RESULTS_SUMMARY.md").write_text("\n".join(summary), encoding="utf-8")


def math_ceil(value):
    return int(np.ceil(value))
