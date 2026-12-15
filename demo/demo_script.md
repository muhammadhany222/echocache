# Live demo script (≈5 min)

**Setup (before the presentation, on the VM):**
```bash
cd ~/echocache && source /opt/echocache/venv/bin/activate && git pull
python -m demo.find_examples          # prints real QQP pairs -> pick one from A and one from B
nohup uvicorn demo.api:app --host 127.0.0.1 --port 8000 > api.log 2>&1 &
nohup streamlit run demo/ui.py --server.port 8501 --server.address 127.0.0.1 --server.headless true > ui.log 2>&1 &
```
Laptop: `ssh -L 8501:localhost:8501 mohamed@172.160.255.152`, open http://localhost:8501.
Second window: `ssh mohamed@172.160.255.152` then `htop` (proof it runs on the Azure VM).

**Flow (tick "Send to all four modes"):**
1. **Azure portal (30 s):** rg-echocache resources, VM CPU chart, Blob folders raw/processed/results.
2. **Cold question:** "How can I learn Python quickly?" → all MISS, ~6–7 s; point at `htop` (ollama busy on the VM).
3. **Easy paraphrase:** "What is the fastest way to learn Python?" → B3 + EchoCache HIT in ms, no-cache/exact miss.
4. **Pair A (the gain):** ask the *cached* question, then the *new* one → B3 MISS (similarity below its τ),
   EchoCache HIT via `borderline_accept` (verifier confirmed it is the same question).
5. **Pair B (the safety):** ask the *cached* question, then the look-alike → EchoCache `borderline_reject` → LLM is
   called, correctly, because the questions differ.
6. **Running totals:** hit rate, mean latency, time and $ saved per mode.
7. Switch to slides: Table III, frontier figure, load test.

Calibrated settings shown at the top of the UI (δ = 1%): B3 τ = 0.95; EchoCache τ_low = 0.90, τ_high = 0.96, γ = 0.9.
