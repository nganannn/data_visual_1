# Temporal RQ2 benchmark and handoff to RQ3

Train: 11,863 invoices / 569 types. Validation: 3,955 invoices. Test excluded from fitting and selection.
Selected **T02_CoCount**, Max-Min Stability S=0.8636638946432404. Supplementary validation min Recall@10=0.09923307.
15 graph configurations; gamma=1. Each train graph uses 20 Louvain seeds (ARI medoid) and 10 identical 80% train-invoice subsamples for both algorithms.
Selection maximizes S=min(GreedyDataARI,LouvainDataARI,LouvainSeedARI), using unrounded train-only stability. Ties use active coverage, minimum Q, lower T, then CoCount/Jaccard/Lift. Validation Recall@10 is supplementary and never selects the configuration.
The locked configuration is refitted on train+validation and exported to models_for_rq3.pkl. Notebook 06 only interprets that model and evaluates test.

## Selected training graph

     Config  Threshold  Weight  Nodes  Edges  ActiveNodes  ActiveCoverage  Isolates  Components                                                      GraphSHA256 Algorithm Status  Modularity  Communities  LargestCommunitySize  LargestCommunityShare  LargestActiveCommunityShare  SingletonCount  SingletonShare  ActiveSingletonCount  ActiveSingletonShare  ActiveCommunities  Nondegenerate  DataARI  DataARISD  DataARIMin  ActiveDataARI  ActiveDataARISD  RepresentativeSeed  SeedARI  SeedARISD  ActiveSeedARI  ActiveSeedARISD  MeanSeedModularity
T02_CoCount          2 CoCount    569 106614          557         0.97891        12          13 653df206cb18d966b5b9611f2ab0ffa6290cc7c48c0d8e33e3b98287f36f230a    Greedy   PASS    0.046689           16                   287               0.504394                     0.515260              12         0.02109                     0                   0.0                  4           True 0.885854   0.020388    0.837934       0.881295         0.021171                 NaN      NaN        NaN            NaN              NaN                 NaN
T02_CoCount          2 CoCount    569 106614          557         0.97891        12          13 653df206cb18d966b5b9611f2ab0ffa6290cc7c48c0d8e33e3b98287f36f230a   Louvain   PASS    0.047435           16                   261               0.458699                     0.468582              12         0.02109                     0                   0.0                  4           True 0.863664   0.031226    0.806882       0.859894         0.032054                14.0 0.878456   0.063779       0.875344         0.065136            0.047666

## Train + validation refit

     Config  Threshold  Weight  Nodes  Edges  ActiveNodes  ActiveCoverage  Isolates  Components                                                      GraphSHA256 Algorithm  Modularity  Nondegenerate  Communities  ActiveCommunities  LargestCommunitySize  SingletonShare
T02_CoCount          2 CoCount    587 114817          571        0.972743        16          17 eeaaf46a8fd3af3969a43768ffbf0f8ea68b716ed2fba4caf4b8d5e84fc826cf    Greedy    0.041473           True           19                  3                   298        0.027257
T02_CoCount          2 CoCount    587 114817          571        0.972743        16          17 eeaaf46a8fd3af3969a43768ffbf0f8ea68b716ed2fba4caf4b8d5e84fc826cf   Louvain    0.045294           True           20                  4                   216        0.027257
Only communities containing active nodes are interpreted; isolated singletons are reported separately.

## Limitations

The historical test period was previously inspected; a new period is needed for a prospective confirmatory claim. The manual description-based taxonomy is treated as frozen metadata; historical availability is not independently established. Stability is not accuracy, and basket recovery is not causal revenue uplift.

Figures: outputs/rq2 (PNG only). Tables and model: outputs/rq2_temporal.