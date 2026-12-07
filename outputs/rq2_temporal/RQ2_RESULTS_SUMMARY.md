# Temporal RQ2 benchmark and handoff to RQ3

Train: 11,863 invoices / 569 types. Validation: 3,955 invoices. Test excluded from fitting and selection.
Selected **T10_CoCount**, validation max-min RoundRobin Recall@10=0.11383479.
15 graph configurations; gamma=1. Each train graph uses 20 Louvain seeds (ARI medoid) and 10 identical 80% train-invoice subsamples for both algorithms.
DataARI and SeedARI describe training stability. S=min(GreedyDataARI,LouvainDataARI,LouvainSeedARI) is a diagnostic; selection uses held-out validation Recall@10, not S or test outcomes.
The locked configuration is refitted on train+validation and exported to models_for_rq3.pkl. Notebook 06 only interprets that model and evaluates test.

## Selected training graph

     Config  Threshold  Weight  Nodes  Edges  ActiveNodes  ActiveCoverage  Isolates  Components                                                      GraphSHA256 Algorithm Status  Modularity  Communities  LargestCommunitySize  LargestCommunityShare  LargestActiveCommunityShare  SingletonCount  SingletonShare  ActiveSingletonCount  ActiveSingletonShare  ActiveCommunities  Nondegenerate  DataARI  DataARISD  DataARIMin  ActiveDataARI  ActiveDataARISD  RepresentativeSeed  SeedARI  SeedARISD  ActiveSeedARI  ActiveSeedARISD  MeanSeedModularity
T10_CoCount         10 CoCount    569  65109          502         0.88225        67          68 c482c36fd5874cd10e821d68b6c9ec9a83f8b450cd880e377762843b6c49a267    Greedy   PASS    0.048311           69                   252               0.442882                     0.501992              67         0.11775                     0                   0.0                  2           True 0.839877   0.030179    0.791104       0.806543         0.036136                 NaN      NaN        NaN            NaN              NaN                 NaN
T10_CoCount         10 CoCount    569  65109          502         0.88225        67          68 c482c36fd5874cd10e821d68b6c9ec9a83f8b450cd880e377762843b6c49a267   Louvain   PASS    0.049380           70                   257               0.451670                     0.511952              67         0.11775                     0                   0.0                  3           True 0.687533   0.121356    0.546613       0.652014         0.132774                 6.0 0.870332   0.081724       0.852668         0.090827            0.049515

## Limitations

The historical test period was previously inspected; a new period is needed for a prospective confirmatory claim. The manual description-based taxonomy is treated as frozen metadata; historical availability is not independently established. Stability is not accuracy, and basket recovery is not causal revenue uplift.

Figures: outputs/rq2 (PNG only). Tables and model: outputs/rq2_temporal.