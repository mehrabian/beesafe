# BeeSafe glossary

| Term | Meaning in this project |
|------|-------------------------|
| ApisTox | Benchmark dataset of honey-bee acute toxicity labels (CC-BY-NC-4.0) |
| ECOTOX | EPA ecotoxicology knowledgebase raw LD50 export |
| PPDB / BPDB | Pesticide / Biopesticide Properties Databases (AERU Hertfordshire) |
| LD50 | Median lethal dose; here µg/bee for acute adult exposure |
| EPA binary label | Toxic if LD50 ≤ 11 µg/bee (highly + moderately toxic) |
| ppdb_level | Ternary severity: 0 non / 1 moderate / 2 high (PPDB scheme) |
| MaxMin split | Chemical-diversity holdout from ApisTox |
| Time split | Train on older first-publication years, test on newer |
| Scaffold split | Bemis–Murcko scaffold-grouped split (ours) |
| Morgan / ECFP | Circular fingerprint features (radius 2, 2048 bits) |
| AUROC / AUPRC / MCC | Ranking and imbalance-aware classification metrics |
| Calibration | Isotonic mapping so predicted probabilities match empirical frequencies |
| Applicability domain (AD) | Whether a query is similar enough to training chemistry (Tanimoto NN) |
| Toxicophore | Structural motif associated with toxicity (neonicotinoid, OP, carbamate, pyrethroid) |
