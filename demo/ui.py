"""Streamlit UI for the live demo (Mohamed).  Run on the VM:
    streamlit run demo/ui.py --server.port 8501 --server.address 0.0.0.0
(open port 8501 in the VM's NSG only during the demo)."""
import os, requests, pandas as pd, streamlit as st

API = os.getenv("DEMO_API", "http://localhost:8000")
st.set_page_config(page_title="EchoCache demo", layout="wide")
st.title("EchoCache — semantic caching on Azure")
try:
    h = requests.get(f"{API}/health", timeout=5).json()
    st.caption(f"Calibrated for δ={float(h['delta']):.0%}: B3 τ={h['b3_tau']} · EchoCache τ_low={h['echocache']['tau_low']}, τ_high={h['echocache']['tau_high']}, γ={h['echocache']['gamma']}")
except Exception:
    pass
st.caption(f"Served by EC2 instance {h.get('host','?') if 'h' in dir() else '?'} behind an Application Load Balancer · LLM qwen2.5:1.5b via Ollama · Embeddings all-MiniLM-L6-v2 · Verifier NLI cross-encoder")

modes = {"EchoCache (proposed)": "echocache", "Fixed threshold (B3)": "threshold",
         "Exact match (B2)": "exact", "No cache (B1)": "no_cache"}
c1, c2 = st.columns([3, 1])
prompt = c1.text_input("Ask a question", placeholder="How can I learn Python quickly?")
label = c2.selectbox("Cache", list(modes))
compare = st.checkbox("Send to all four modes (comparison)")

if st.button("Ask", type="primary") and prompt:
    for m in (modes.values() if compare else [modes[label]]):
        with st.spinner(f"{m} …"):
            r = requests.post(f"{API}/ask", json={"prompt": prompt, "mode": m}, timeout=120).json()
        badge = "🟢 HIT" if r["hit"] else "🔴 MISS → LLM"
        st.subheader(f"{m}: {badge}  ·  {r['latency_ms']['total']:.0f} ms")
        cols = st.columns(4)
        cols[0].metric("Band", r["band"])
        cols[1].metric("Similarity", f"{r['similarity']:.3f}" if r["similarity"] is not None else "–")
        cols[2].metric("Cache lookup", f"{r['lookup_ms']:.0f} ms" if r.get("lookup_ms") is not None else "–")
        cols[3].metric("LLM time", f"{r['latency_ms']['llm']:.0f} ms")
        if r.get("matched_prompt"):
            st.caption(f"Nearest cached prompt: “{r['matched_prompt']}”")
        st.write(r["answer"])
        st.divider()

st.header("Running totals")
try:
    s = requests.get(f"{API}/stats", timeout=5).json()
    st.dataframe(pd.DataFrame(s).T, use_container_width=True)
except Exception as e:
    st.warning(f"API not reachable: {e}")
if st.button("Reset caches"):
    requests.post(f"{API}/reset")
