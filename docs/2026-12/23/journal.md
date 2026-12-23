# 2026-12-23

- Final deck now has 22 slides. New: slide 2 (general topic: opinion search between information
  retrieval and opinion mining), slide 3 (real BM25 results for "Great food but poor service",
  1 of 10 right) and slide 18 (demo guide). Contents and outro reordered to match the talk; the
  remaining Vietnamese speaker notes in this deck are now English.
- Fixed two defects found by rendering every slide in PowerPoint: a source line overlapping the
  logo on the parser slide, and chart labels rounding 0.49547 to 0.496 (both decks).
- Started the Solr demo with `start_demo.ps1` and checked the demo queries. Relevant in the top 10
  (keyword AND, BM25, original NLI, fine-tuned NLI): "Great food but poor service." 0, 1, 6, 6;
  "The waiter was rude." 0, 4, 7, 10; "bad service" 0, 4, 9, 10.
- No experiment was run and no reported result changed.
