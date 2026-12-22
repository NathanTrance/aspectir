# Generated statistics (do not edit; rerun compute_stats.py)

## Macro metrics (test unless key says dev)
- bm25: ndcg@10=0.167, mrr@10=0.211, p@10=0.1247, recall@100=0.5758, map@100=0.111
- minilm: ndcg@10=0.2117, mrr@10=0.2899, p@10=0.1409, recall@100=0.6123, map@100=0.1437
- qwen06: ndcg@10=0.2215, mrr@10=0.2803, p@10=0.1515, recall@100=0.6381, map@100=0.159
- qwen4b: ndcg@10=0.2685, mrr@10=0.3245, p@10=0.1747, recall@100=0.6725, map@100=0.1852
- hybrid: ndcg@10=0.2516, mrr@10=0.3157, p@10=0.1652, recall@100=0.668, map@100=0.1747
- rr4b: ndcg@10=0.158, mrr@10=0.2026, p@10=0.1222, recall@100=0.668, map@100=0.1081
- t1_s42: ndcg@10=0.2417, mrr@10=0.2984, p@10=0.1773, recall@100=0.7179, map@100=0.1746
- t1_s123: ndcg@10=0.234, mrr@10=0.2917, p@10=0.1717, recall@100=0.7117, map@100=0.1689
- t1_s456: ndcg@10=0.2374, mrr@10=0.2902, p@10=0.1753, recall@100=0.7191, map@100=0.1709
- t2_s42: ndcg@10=0.1618, mrr@10=0.2409, p@10=0.1273, recall@100=0.519, map@100=0.094
- t2_s123: ndcg@10=0.1501, mrr@10=0.2365, p@10=0.1182, recall@100=0.4941, map@100=0.0863
- t2_s456: ndcg@10=0.1597, mrr@10=0.2442, p@10=0.1222, recall@100=0.5121, map@100=0.1
- a1_s42: ndcg@10=0.18, mrr@10=0.2561, p@10=0.1348, recall@100=0.5631, map@100=0.115
- a2_s42: ndcg@10=0.1795, mrr@10=0.2489, p@10=0.1399, recall@100=0.5819, map@100=0.1143
- a3_s42: ndcg@10=0.1702, mrr@10=0.2483, p@10=0.1323, recall@100=0.5362, map@100=0.1027
- t1_conv: ndcg@10=0.2357, mrr@10=0.2958, p@10=0.1742, recall@100=0.7122, map@100=0.1686
- t2_conv: ndcg@10=0.1553, mrr@10=0.226, p@10=0.1227, recall@100=0.518, map@100=0.0915
- t1_4b: ndcg@10=0.253, mrr@10=0.3284, p@10=0.1788, recall@100=0.6907, map@100=0.1797
- t2_4b: ndcg@10=0.1697, mrr@10=0.2499, p@10=0.1288, recall@100=0.4903, map@100=0.0863
- r16_t1: ndcg@10=0.3851, mrr@10=0.4725, p@10=0.2978, recall@100=0.7343, map@100=0.2583
- r16_t2: ndcg@10=0.404, mrr@10=0.5305, p@10=0.3022, recall@100=0.7184, map@100=0.2536
- o3_bm25: ndcg@10=0.2872, mrr@10=0.3722, p@10=0.1763, recall@100=0.5758, map@100=0.1976
- o3_dense: ndcg@10=0.2724, mrr@10=0.3512, p@10=0.1591, recall@100=0.6381, map@100=0.2048
- o3_hybrid: ndcg@10=0.2986, mrr@10=0.3733, p@10=0.1793, recall@100=0.668, map@100=0.2209
- t2r: ndcg@10=0.3102, mrr@10=0.3902, p@10=0.197, recall@100=0.7179, map@100=0.2305
- o3ft_hybrid: ndcg@10=0.4615, mrr@10=0.5326, p@10=0.2586, recall@100=0.668, map@100=0.342
- bm25_ft: ndcg@10=0.4144, mrr@10=0.513, p@10=0.2177, recall@100=0.5758, map@100=0.3058
- bm25_zs: ndcg@10=0.2855, mrr@10=0.365, p@10=0.1758, recall@100=0.5758, map@100=0.1967
- hybrid_dev: ndcg@10=0.2272, mrr@10=0.2842, p@10=0.1636, recall@100=0.6317, map@100=0.1559
- rr06_dev: ndcg@10=0.2139, mrr@10=0.2641, p@10=0.15, recall@100=0.6317, map@100=0.1389
- rr4b_dev: ndcg@10=0.1471, mrr@10=0.1906, p@10=0.1136, recall@100=0.6317, map@100=0.1049
- rr06ft_pointwise_dev: ndcg@10=0.1936, mrr@10=0.2646, p@10=0.146, recall@100=0.6317, map@100=0.1315
- rr06ft_pairwise_dev: ndcg@10=0.1368, mrr@10=0.1819, p@10=0.1172, recall@100=0.6317, map@100=0.0893
- t1_avg: ndcg@10=0.2377, mrr@10=0.2934, p@10=0.1747, recall@100=0.7162, map@100=0.1715
- t2_avg: ndcg@10=0.1572, mrr@10=0.2405, p@10=0.1226, recall@100=0.5084, map@100=0.0934

## Seeds
{"t1": {"values": [0.2417, 0.234, 0.2374], "mean": 0.2377, "std": 0.0039}, "t2": {"values": [0.1618, 0.1501, 0.1597], "mean": 0.1572, "std": 0.0062}}

## Comparisons (family)
- O3(hybrid) - hybrid: 0.2986 vs 0.2516  diff=0.047 CI=[0.0103, 0.0872] p_perm=0.0163 p_holm=0.0326 W/T/L=[35, 39, 25] n=99
- T2R - T1(s42): 0.3102 vs 0.2417  diff=0.0685 CI=[0.0296, 0.1091] p_perm=0.0002 p_holm=0.0008 W/T/L=[41, 35, 23] n=99
- T2R - frozen 4B: 0.3102 vs 0.2685  diff=0.0417 CI=[0.0044, 0.0773] p_perm=0.0320 p_holm=0.0326 W/T/L=[44, 32, 23] n=99
- T1 - T2 (3-seed avg): 0.2377 vs 0.1572  diff=0.0805 CI=[0.0488, 0.1126] p_perm=0.0001 p_holm=0.0005 W/T/L=[53, 31, 15] n=99
- Reranker-4B - hybrid: 0.158 vs 0.2516  diff=-0.0936 CI=[-0.1364, -0.0502] p_perm=0.0002 p_holm=0.0008 W/T/L=[21, 32, 46] n=99

## Comparisons (descriptive)
- O3(BM25) - BM25: 0.2872 vs 0.167  diff=0.1202 CI=[0.0671, 0.1735] p_perm=0.0001 W/T/L=[46, 35, 18] n=99
- O3(dense) - Qwen0.6B: 0.2724 vs 0.2215  diff=0.0509 CI=[0.0185, 0.0845] p_perm=0.0022 W/T/L=[34, 40, 25] n=99
- hybrid - BM25: 0.2516 vs 0.167  diff=0.0846 CI=[0.057, 0.1145] p_perm=0.0001 W/T/L=[49, 36, 14] n=99
- T2R - BM25: 0.3102 vs 0.167  diff=0.1432 CI=[0.0863, 0.1997] p_perm=0.0001 W/T/L=[50, 31, 18] n=99
- O3(hybrid) - frozen 4B: 0.2986 vs 0.2685  diff=0.0301 CI=[-0.0021, 0.065] p_perm=0.0919 W/T/L=[35, 34, 30] n=99
- T1(s42) - frozen 0.6B: 0.2417 vs 0.2215  diff=0.0202 CI=[-0.0231, 0.0639] p_perm=0.3797 W/T/L=[39, 32, 28] n=99
- T1 - T2 s42: 0.2417 vs 0.1618  diff=0.0799 CI=[0.0473, 0.1127] p_perm=0.0001 W/T/L=[48, 34, 17] n=99
- T1 - T2 s123: 0.234 vs 0.1501  diff=0.0839 CI=[0.0526, 0.118] p_perm=0.0001 W/T/L=[47, 37, 15] n=99
- T1 - T2 s456: 0.2374 vs 0.1597  diff=0.0776 CI=[0.0433, 0.1116] p_perm=0.0001 W/T/L=[52, 34, 13] n=99
- T1 - T2 (256 steps): 0.2357 vs 0.1553  diff=0.0804 CI=[0.0442, 0.119] p_perm=0.0001 W/T/L=[43, 35, 21] n=99
- T1 - T2 (4B): 0.253 vs 0.1697  diff=0.0833 CI=[0.0424, 0.1227] p_perm=0.0003 W/T/L=[45, 36, 18] n=99
- A1 - T2 s42: 0.18 vs 0.1618  diff=0.0182 CI=[0.0059, 0.033] p_perm=0.0040 W/T/L=[32, 53, 14] n=99
- A2 - T2 s42: 0.1795 vs 0.1618  diff=0.0177 CI=[0.0079, 0.0283] p_perm=0.0003 W/T/L=[38, 49, 12] n=99
- A3 - T2 s42: 0.1702 vs 0.1618  diff=0.0084 CI=[0.0, 0.0169] p_perm=0.0562 W/T/L=[29, 54, 16] n=99
- T1 - T2 (rest16): 0.3851 vs 0.404  diff=-0.0188 CI=[-0.0454, 0.0079] p_perm=0.1834 W/T/L=[11, 14, 20] n=45

## Comparisons (nli_ft)
- NLI-FT(hybrid) - NLI(hybrid): 0.4615 vs 0.2986  diff=0.1629 CI=[0.1147, 0.2135] p_perm=0.0001 p_holm=0.0003 W/T/L=[61, 24, 14] n=99
- NLI-FT(hybrid) - frozen 4B: 0.4615 vs 0.2685  diff=0.193 CI=[0.1398, 0.2506] p_perm=0.0001 p_holm=0.0003 W/T/L=[65, 19, 15] n=99
- NLI-FT(BM25) - NLI(BM25), both dev-selected: 0.4144 vs 0.2855  diff=0.1289 CI=[0.0762, 0.1832] p_perm=0.0001 p_holm=0.0003 W/T/L=[54, 31, 14] n=99

## Comparisons (nli_ft_descriptive)
- NLI-FT(hybrid) - hybrid: 0.4615 vs 0.2516  diff=0.2099 CI=[0.1569, 0.2647] p_perm=0.0001 W/T/L=[66, 17, 16] n=99
- NLI-FT(hybrid) - T2R: 0.4615 vs 0.3102  diff=0.1513 CI=[0.102, 0.2045] p_perm=0.0001 W/T/L=[59, 22, 18] n=99
- NLI-FT(hybrid) - BM25: 0.4615 vs 0.167  diff=0.2945 CI=[0.2371, 0.3553] p_perm=0.0001 W/T/L=[75, 17, 7] n=99
- NLI-FT(BM25) - BM25: 0.4144 vs 0.167  diff=0.2473 CI=[0.1863, 0.3072] p_perm=0.0001 W/T/L=[66, 22, 11] n=99
- NLI(BM25, dev-selected) - BM25: 0.2855 vs 0.167  diff=0.1185 CI=[0.0587, 0.1782] p_perm=0.0001 W/T/L=[46, 33, 20] n=99

## MDE
{"T2R - T1(s42)": 0.0559, "O3(hybrid) - hybrid": 0.0544, "T1 - T2 (3-seed avg)": 0.0471}

## dev grid
{"t1pool_lam0.4_product": 0.2927, "t1pool_lam0.5_product": 0.2923, "t1pool_lam0.6_product": 0.2885}

## Fine-tuned NLI (D-027)
opinion F1 test @0.5: {"p": 0.2016, "r": 0.8457, "f1": 0.3256}
opinion F1 test @0.95 (dev-chosen): {"p": 0.2981, "r": 0.5949, "f1": 0.3972}
eval: {"grid_stats_test": {"zs": {"cells": 10800, "share_gt_0.5": 0.0887, "share_gt_0.95": 0.039, "labelled_aspects_with_a_polarity_ge_0.5": 0.3274, "unlabelled_aspects_with_a_polarity_ge_0.5": 0.1579}, "ft": {"cells": 10800, "share_gt_0.5": 0.3499, "share_gt_0.95": 0.1847, "labelled_aspects_with_a_polarity_ge_0.5": 0.9845, "unlabelled_aspects_with_a_polarity_ge_0.5": 0.9822}}, "bm25_pool": {"zs": {"dev_choice": {"normalization": "minmax", "aggregation": "product", "lambda": 1.0}, "dev_ndcg@10": 0.2679, "test_ndcg@10": 0.2855}, "ft": {"dev_choice": {"normalization": "minmax", "aggregation": "mean", "lambda": 1.0}, "dev_ndcg@10": 0.4356, "test_ndcg@10": 0.4144}}, "hybrid_dev_lambda1": {"zs": {"mean": 0.266, "product": 0.2666, "min": 0.261}, "ft": {"mean": 0.4601, "product": 0.4573, "min": 0.4525}}, "diagnostics_test": {"BM25": {"polarity_mismatch@10": 0.2242, "partial_constraint_rate@10": 0.2268}, "BM25 + zero-shot NLI": {"polarity_mismatch@10": 0.149, "partial_constraint_rate@10": 0.2864}, "BM25 + fine-tuned NLI": {"polarity_mismatch@10": 0.0864, "partial_constraint_rate@10": 0.3687}}, "nli_training_set": {"examples": 99260, "entailment": 31380, "contradiction": 67880, "train_sentences": 3149, "matches_training_run": true}}