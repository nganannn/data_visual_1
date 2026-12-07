# RQ3 - Community interpretation and cross-selling

Louvain configuration provided by notebook 05: T10_CoCount, gamma=1. Refit train + validation invoices: 15,818; test invoices: 3,955; cutoff: 2011-10-26 13:27:00.
Invoice date is the latest line timestamp (invoice completion). 42 invoices have multiple line timestamps. Equal timestamps stay in the same split; every training line predates the cutoff.
Evaluated 3,578 multi-type test invoices. Excluded 377 single-type invoices because no other type can be recovered.

## Model selection

Notebook 03 defines 11,863 train, 3,955 validation and 3,955 test invoices. Notebook 05 searched 15 graph configurations using train-only graphs and 20-seed medoid Louvain. Select the shared configuration by the unrounded minimum of the two algorithms' RoundRobin validation Recall@10. Tie-break by training coverage, minimum training Q, lower T, then weight order. RQ2 refits both algorithms on train + validation; RQ3 consumes only its Louvain partition. Candidate ranking remains Jaccard across graph weighting schemes. No test score enters selection.

## Interpretation

Only Louvain communities from the RQ2 train+validation refit are interpreted here. The train-only comparison partition is not reused directly on test. Key types are ranked by within-community weighted strength, followed by total strength and frequency. Community labels are descriptive lists of central types, not validated business categories. Unresolved labels remain in graph computation but are excluded from recommendable candidates.

Candidate links require refit-period CoCount >= T. Support, directional Confidence, Lift and Jaccard are recomputed using training invoices only. Top opportunities additionally require Lift > 1; this is an exploratory association filter, not a causal claim.

## Round-Robin and evaluation

Group an anchor's eligible neighbors by candidate community; rank within each bucket by Jaccard, Confidence, CoCount and product ID. Visit buckets in order of their best candidate and take one item per bucket per round. No candidates are added by fallback. JaccardRank uses the same candidate pool; Popularity recommends globally frequent verified training types, so its larger pool is explicit.

For each multi-type future invoice, one anchor is selected by a fixed SHA-256 rule independent of model scores; all other types form the hidden relevant set. Candidate generation never sees that hidden set. Each invoice has equal weight. Cold anchors remain in denominators. Precision divides by K even when fewer than K recommendations exist; Recall divides by all hidden types, including unseen or unresolved types. NDCG uses binary relevance. Availability, returned length, catalog coverage and recommended-community counts expose sparse or diversified lists. Monthly metrics use the same frozen training model.

## Results

| Algorithm | Method | K | Precision | Recall | HitRate | NDCG | CatalogCoverage |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Louvain | JaccardRank | 5 | 0.16473 | 0.08980 | 0.51034 | 0.19395 | 0.61319 |
| Louvain | JaccardRank | 10 | 0.14019 | 0.13636 | 0.63779 | 0.18998 | 0.67023 |
| Louvain | Popularity | 5 | 0.26998 | 0.12386 | 0.69788 | 0.30490 | 0.01070 |
| Louvain | Popularity | 10 | 0.21247 | 0.18012 | 0.79346 | 0.27930 | 0.01961 |
| Louvain | RoundRobin | 5 | 0.15757 | 0.08084 | 0.50419 | 0.18491 | 0.57219 |
| Louvain | RoundRobin | 10 | 0.14139 | 0.13062 | 0.65484 | 0.18552 | 0.64528 |

## Limitations

Notebook 05 owns train/validation search, locking and refitting. This notebook reads its exported model and only evaluates test; it neither selects a configuration nor fits communities. However, this historical test period was already inspected in the previous exploratory run; this corrected pipeline does not make it a newly unseen prospective test. The description-based manual taxonomy is treated as frozen external metadata, but its availability before the cutoff has not been independently established. Future-only types are excluded from fitted graphs and recommendation catalogs. A new independent period is required for confirmatory claims. One-anchor basket recovery measures co-purchase relevance, not sequential purchase prediction, customer response, revenue, profit or causal sales uplift. Large invoices can influence graph fitting. No significance claim follows from these descriptive means. Round-Robin need not outperform pure ranking; it can trade relevance for diversity. Do not interpret community membership as a guaranteed cross-selling opportunity.

## Outputs

Tables: outputs/rq3_cross_selling/tables. Figures: outputs/rq3 (PNG only). Reproduce: python scripts/rq3_cross_selling.py.