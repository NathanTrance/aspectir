# Journal — 2026-12-21

## Done
- **Apache Solr demo** (`demo/solr/`, D-026). Solr 10.1.0 standalone; 800 MAMS dev + test sentences indexed with gold labels and cached NLI scores. Web page with keyword AND, BM25 and BM25 + opinion re-rank side by side; one-command launcher `start_demo.ps1`.
- **Solr-backed evaluation**: test nDCG@10 AND 0.000, BM25 0.141, re-rank 0.298 (+0.156 [0.103, 0.214]); λ = 1.0 chosen on dev; Solr's native `rq` matches the fusion code on 198/198 queries.
- Found: on Windows, `localhost` costs ~2 s per request (IPv6 first); the demo uses 127.0.0.1.
- Found: the parser binds aspects to the nearest sentiment word by character distance, so "delicious food but terrible service" is misread. Not changed (all runs depend on it); documented.
- Local data: the rebuilt benchmark is copied into `data/prepared/` (git-ignored).

## Open (for the final presentation on Friday)
- Fine-tune the NLI reranker (training code here, run on the GPU machine).
- Slides: parser, reranker design, Solr demo; move finished items out of "next steps".
- Human qrel audit → kappa.
