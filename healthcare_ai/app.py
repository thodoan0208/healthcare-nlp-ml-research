"""Launch from repository root: python -m streamlit run healthcare_ai/app.py."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import streamlit as st
from healthcare_ai.assistant import Assistant
st.set_page_config(page_title="Healthcare Chat AI | Tracy Doan",page_icon="💬",layout="centered")
st.title("Healthcare Chat AI")
st.caption("MSc research extension • Synthetic administrative knowledge base")
st.warning("Portfolio demo only. Not a real clinic, not medical advice, not for diagnosis or prescriptions. Do not share personal or patient data.")
@st.cache_resource
def load_assistant(): return Assistant()
bot=load_assistant()
st.sidebar.header("Knowledge base")
for f in bot.faq: st.sidebar.write(f'{f["id"]} — {f["topic"]}')
st.markdown("Ask a generic English administrative question, e.g. **How do I book an appointment?**")
query=st.text_input("Your question",max_chars=250)
if st.button("Ask",type="primary") and query.strip():
    result=bot.answer(query)
    st.write(result.answer)
    if result.source_id:
        st.caption(f"Source: {result.source_id} · Synthetic FAQ · Similarity {result.similarity:.2f} (not confidence)")
st.caption("No external LLM call or conversation logging in application code. Hosting/platform logs may differ.")
