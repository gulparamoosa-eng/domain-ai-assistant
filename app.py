import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

REPO = "gulparamoosa/domain-assistant"   # model published on the Hugging Face Hub

st.set_page_config(page_title="Domain AI Assistant", layout="wide")


@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(REPO)
    model = AutoModelForCausalLM.from_pretrained(REPO)
    model.eval()
    return tokenizer, model


tok, model = load_model()


def answer(question, temperature, top_p, max_new):
    prompt = f"### Instruction:\n{question}\n\n### Response:\n"
    inputs = tok(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            do_sample=True,
            temperature=float(temperature),
            top_p=float(top_p),
            max_new_tokens=int(max_new),
            pad_token_id=tok.eos_token_id,
        )
    text = tok.decode(out[0], skip_special_tokens=True)
    return text.split("### Response:")[-1].strip()


st.title("Domain AI Assistant")
st.caption(f"Model loaded directly from the Hugging Face Hub: {REPO}")

examples = [
    "What is photosynthesis?",
    "How can I improve my study habits?",
    "What is a computer network?",
]
choice = st.selectbox("Pick an example question or type your own below", [""] + examples)
question = st.text_area("Your question", choice if choice else "What is photosynthesis?", height=100)

c1, c2, c3 = st.columns(3)
temperature = c1.slider("Temperature", 0.1, 1.5, 0.7, 0.05)
top_p = c2.slider("Top-p", 0.1, 1.0, 0.9, 0.05)
max_new = c3.slider("Max new tokens", 20, 200, 80)

if st.button("Generate answer"):
    if not question.strip():
        st.warning("Please type a question.")
    else:
        with st.spinner("Thinking..."):
            st.subheader("Answer")
            st.write(answer(question, temperature, top_p, max_new))
