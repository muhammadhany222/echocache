# Live demo script (≈4 min)
1. Show Azure portal: rg-echocache (VM running, storage account, Foundry), Blob containers with data/results.
2. SSH to VM: `htop` + `ollama ps` → everything runs on Azure.
3. UI, tick "Send to all four modes":
   a. "How can I learn Python quickly?" → all MISS (~7 s each, LLM called). Cache now holds it.
   b. Paraphrase: "What is the fastest way to learn Python?" → no_cache/exact MISS; threshold + EchoCache HIT in ms.
   c. Look-alike, different meaning: "How can I learn Java quickly?" → fixed threshold may HIT (wrong answer!);
      EchoCache lands in the borderline band, verifier rejects → MISS (correct).
4. Show running totals table: hit rate, mean latency, time and $ saved.
5. Show results graphs (Shahd) + Table III (Youssef).
Tip: test step 3c beforehand and adjust the example pair if needed — use whatever pair genuinely shows the effect.
