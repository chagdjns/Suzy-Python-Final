from __future__ import annotations

import streamlit as st
import pandas as pd

from src.data import load_gdpval, dataset_to_frame, unique_sorted, filter_frame
from src.model import load_text2text_model, generate_answer, GenerationConfig
from src.ui import inject_css, codebox


st.set_page_config(page_title="GDPVal Demo", page_icon="📦", layout="wide")
inject_css("css/style.css")

st.title("📦 GDPVal: Dataset Browser + Model Interface")
st.caption("Dataset: openai/gdpval • Interface: Streamlit • Model: Hugging Face Transformers")

@st.cache_data(show_spinner=True)
def cached_df(limit: int) -> pd.DataFrame:
    ds = load_gdpval(split="train")
    return dataset_to_frame(ds, limit=limit)

@st.cache_resource(show_spinner=True)
def cached_model(model_id: str):
    return load_text2text_model(model_id)


with st.sidebar:
    st.header("Settings")

    limit = st.slider("Rows to load (lightweight)", min_value=50, max_value=220, value=220, step=10)
    df = cached_df(limit)

    sector_list = ["All"] + unique_sorted(df["sector"])
    occ_list = ["All"] + unique_sorted(df["occupation"])

    sector = st.selectbox("Sector", sector_list, index=0)
    occupation = st.selectbox("Occupation", occ_list, index=0)
    keyword = st.text_input("Keyword search", value="")

    st.divider()
    st.subheader("Model")
    model_id = st.text_input("Hugging Face model id", value="google/flan-t5-small")

    max_new_tokens = st.slider("max_new_tokens", 16, 256, 128, 16)
    temperature = st.slider("temperature", 0.0, 1.5, 0.7, 0.1)
    do_sample = st.checkbox("do_sample", value=True)

    st.markdown('<div class="small-note">Tip: flan-t5-small is lightweight and good for demos.</div>', unsafe_allow_html=True)


filtered = filter_frame(df, sector=sector, occupation=occupation, keyword=keyword)

left, right = st.columns([1.05, 0.95], gap="large")

with left:
    st.subheader("Browse rows")
    st.write(f"Showing **{len(filtered)}** row(s) after filters.")

    show_cols = ["task_id", "sector", "occupation"]
    table_df = filtered[show_cols].copy()

    if len(filtered) == 0:
        st.info("No rows match your filters. Try changing Sector/Occupation/Keyword.")
        st.stop()

    st.dataframe(table_df, use_container_width=True, height=420)

    row_index = st.number_input(
        "Pick a row index (from the filtered list)",
        min_value=0,
        max_value=max(0, len(filtered) - 1),
        value=0,
        step=1,
    )

selected = filtered.iloc[int(row_index)].to_dict()

with right:
    st.subheader("Selected row detail")

    st.write("**task_id**:", selected.get("task_id", ""))
    st.write("**sector**:", selected.get("sector", ""))
    st.write("**occupation**:", selected.get("occupation", ""))

    st.markdown("**prompt**")
    prompt_text = str(selected.get("prompt", "") or "")
    st.text_area("Prompt", value=prompt_text, height=260)

    ref_files = selected.get("reference_files", [])
    st.markdown("**reference_files**")
    st.write(ref_files if ref_files is not None else [])

    st.divider()
    st.subheader("Interact with the model")

    use_prompt = st.checkbox("Use selected prompt as input", value=True)
    user_input = ""
    if use_prompt:
        user_input = prompt_text
    else:
        user_input = st.text_area("Type your own input", value="", height=140)

    run = st.button("Run model")

    if run:
        if not str(user_input).strip():
            st.warning("Input is empty. Please provide text.")
        else:
            with st.spinner("Loading model + generating..."):
                gen = cached_model(model_id)
                cfg = GenerationConfig(
                    max_new_tokens=int(max_new_tokens),
                    temperature=float(temperature),
                    do_sample=bool(do_sample),
                )
                output = generate_answer(gen, user_input, cfg)

            st.success("Done")
            st.markdown("**Model output**")
            codebox(output)
