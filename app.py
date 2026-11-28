
# import json

# import pandas as pd
# import streamlit as st

# from src.pipeline import (
#     DEFAULT_RUBRIC,
#     evaluate,
#     image_from_bytes,
#     load_embedder,
#     make_client,
#     ocr_pages,
#     structure_answers,
# )

# st.set_page_config(page_title="AI Answer Sheet Evaluator", page_icon=":robot_face:", layout="wide")
# st.title("AI Answer Sheet Evaluation (Hugging Face)")
# st.caption("OCR → Question segmentation → Semantic scoring → Confidence scoring")

# with st.sidebar:
#     st.header("Settings")
#     token = st.text_input("Hugging Face token (hf_...)", type="password")
#     ocr_model = st.text_input("OCR / vision model", value="Qwen/Qwen2.5-VL-7B-Instruct")
#     judge_model = st.text_input("Judge model (text)", value="Qwen/Qwen2.5-72B-Instruct")
#     provider = st.text_input("Provider (auto, cohere, cerebras...)", value="auto")
#     mode = st.radio("Input", ["Image (OCR)", "Paste text (skip OCR)"])
#     use_emb = st.checkbox("Use embedding similarity", value=True)
#     w_llm = st.slider("LLM weight in final score", 0.0, 1.0, 0.7, 0.05)
#     use_pre = st.checkbox("Preprocess images", value=True)
#     st.markdown("**Rubric (JSON)**")
#     rubric_text = st.text_area("rubric", json.dumps(DEFAULT_RUBRIC, indent=2), height=350, label_visibility="collapsed")

# files, pasted = None, ""
# if mode == "Image (OCR)":
#     files = st.file_uploader(
#         "Upload answer sheet pages in order (PNG/JPG, or PDF if supported)",
#         type=["png", "jpg", "jpeg", "pdf"],
#         accept_multiple_files=True,
#     )
# else:
#     pasted = st.text_area(
#         "Paste transcription. Separate pages with a line containing only ---",
#         height=250,
#         placeholder="Q1> Explain the water cycle:\nAns> Water evaporates ...\n---\nQ2) ...",
#     )

# ready = bool(token) and (bool(files) if mode == "Image (OCR)" else bool(pasted.strip()))
# if st.button("Evaluate", type="primary", disabled=not ready):
#     try:
#         rubric = json.loads(rubric_text)
#     except json.JSONDecodeError as e:
#         st.error(f"Invalid rubric JSON: {e}")
#         st.stop()

#     try:
#         client = make_client(token, provider)
#         images = []
#         if mode == "Image (OCR)":
#             for f in files:
#                 images += image_from_bytes(f.read(), f.name)
#             prog = st.progress(0.0, text="Extracting text...")
#             raw_pages = ocr_pages(client, ocr_model, images, use_preprocess=use_pre,
#                                   progress=lambda v, t: prog.progress(v, text=t))
#         else:
#             raw_pages = [p.strip() for p in pasted.split("\n---\n") if p.strip()]

#         segs = structure_answers(raw_pages, {int(k) for k in rubric})
#         embedder = load_embedder(client) if use_emb else None
#         with st.spinner("Scoring..."):
#             rows = evaluate(client, judge_model, rubric, segs, embedder, w_llm)
#     except Exception as e:
#         st.error(f"Failed: {e}")
#         st.stop()

#     st.session_state.update(images=images, raw_pages=raw_pages, results=pd.DataFrame(rows))

# if "results" in st.session_state:
#     df = st.session_state["results"]
#     tab1, tab2, tab3 = st.tabs(["Results", "Pages & raw OCR", "Needs human review"])

#     with tab1:
#         c1, c2, c3 = st.columns(3)
#         c1.metric("Total", f"{df['score'].sum():g} / {df['max_score'].sum():g}")
#         c2.metric("Low-confidence answers", int((df["confidence"] == "low").sum()))
#         if df["key_score"].notna().all():
#             c3.metric("Mean abs. error vs key", f"{(df['score'] - df['key_score']).abs().mean():.2f}")
#         color = {"high": "#d4edda", "medium": "#fff3cd", "low": "#f8d7da"}
#         st.dataframe(
#             df.drop(columns=["extracted_text"]).style.map(
#                 lambda v: f"background-color: {color.get(v, '')}", subset=["confidence"]),
#             use_container_width=True,
#         )
#         out = df[["question_no", "extracted_text", "score", "max_score", "key_score", "confidence", "reason"]]
#         d1, d2 = st.columns(2)
#         d1.download_button("Download JSON", out.to_json(orient="records", indent=2), "output.json", "application/json")
#         d2.download_button("Download CSV", out.to_csv(index=False), "output.csv", "text/csv")

#     with tab2:
#         imgs = st.session_state["images"]
#         for i, txt in enumerate(st.session_state["raw_pages"], 1):
#             a, b = st.columns(2)
#             if i <= len(imgs):
#                 a.image(imgs[i - 1], caption=f"Page {i}", use_container_width=True)
#             b.text_area(f"Text page {i}", txt, height=400, key=f"ocr{i}")

#     with tab3:
#         low = df[df["confidence"] != "high"]
#         if low.empty:
#             st.success("All answers are high confidence.")
#         for _, r in low.iterrows():
#             with st.expander(f"Q{r.question_no} · {r.confidence.upper()} · {r.score}/{r.max_score} · {r.reason}"):
#                 st.code(r.extracted_text or "(empty)")
#                 st.caption(f"LLM: {r.llm_score} | Embedding: {r.embedding_score} | Note: {r.llm_note}")
import json

import pandas as pd
import streamlit as st

from src.pipeline import (
    DEFAULT_RUBRIC,
    evaluate,
    image_from_bytes,
    load_embedder,
    make_client,
    ocr_pages,
    structure_answers,
)

st.set_page_config(page_title="AI Answer Sheet Evaluator", page_icon=":robot_face:", layout="wide")
st.title("AI Answer Sheet Evaluation (Gemini)")
st.caption("OCR → Question segmentation → Semantic scoring → Confidence scoring")

SAMPLE_TEXT = """Q1> Explain the water cycle:
Ans> Water evaporates from oceans and land rises and condenses into cloud, falls as precipitation, and flow back via runoff and groundwater.

Q2) Define Photosynthesis ?
Ans Photosynthesis is the process by which green plants use sunlight, water and carbon dioxide to make glucose and release oxygen.

Q3) Name any two renewable energy sources
Ans Solar & wind energy"""

SHEET_RUBRIC = {
    "1": {"question": "Explain the water cycle.", "max_marks": 5,
          "model_answer": "Water evaporates from oceans and land, rises and condenses into clouds, falls as precipitation, and flows back via runoff and groundwater.",
          "key_points": [{"point": "Evaporation", "marks": 1}, {"point": "Condensation / cloud formation", "marks": 1},
                         {"point": "Precipitation", "marks": 1}, {"point": "Runoff / collection", "marks": 1},
                         {"point": "Cycle is continuous", "marks": 1}],
          "expected_score": 4},
    "2": {"question": "Define photosynthesis.", "max_marks": 3,
          "model_answer": "Photosynthesis is the process by which green plants use sunlight, water and carbon dioxide to make glucose and release oxygen.",
          "key_points": [{"point": "Green plants using sunlight", "marks": 1}, {"point": "Uses water and carbon dioxide", "marks": 1},
                         {"point": "Produces glucose and oxygen", "marks": 1}],
          "expected_score": 3},
    "3": {"question": "Name any two renewable energy sources.", "max_marks": 2,
          "model_answer": "Solar and wind energy (also hydro, geothermal, biomass).",
          "key_points": [{"point": "First valid source", "marks": 1}, {"point": "Second valid source", "marks": 1}],
          "expected_score": 2},
}

with st.sidebar:
    st.header("Settings")
    token = st.text_input("Google AI Studio API key", type="password")
    mode = st.radio("Input", ["Image (OCR)", "Paste text (skip OCR)"])
    model_name = st.text_input("Gemini model (OCR + judge)", value="gemini-3.8-flash")
    use_pre = st.checkbox("Preprocess images", value=True)
    w_llm = 1.0
    use_emb = False
    st.markdown("**Rubric (JSON)**")
    rubric_text = st.text_area("rubric", json.dumps(SHEET_RUBRIC, indent=2), height=350, label_visibility="collapsed")

files, pasted = None, ""
if mode == "Image (OCR)":
    files = st.file_uploader(
        "Upload answer sheet pages in order (PNG/JPG)",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
    )
else:
    pasted = st.text_area(
        "Paste transcription. Separate pages with a line containing only ---",
        value=SAMPLE_TEXT, height=280,
    )

ready = bool(token) and (bool(files) if mode == "Image (OCR)" else bool(pasted.strip()))
if st.button("Evaluate", type="primary", disabled=not ready):
    try:
        rubric = json.loads(rubric_text)
    except json.JSONDecodeError as e:
        st.error(f"Invalid rubric JSON: {e}")
        st.stop()

    images = []
    try:
        if mode == "Image (OCR)":
            try:
                ocr_client = make_client(token)
                for f in files:
                    images += image_from_bytes(f.read(), f.name)
                prog = st.progress(0.0, text="Extracting text...")
                raw_pages = ocr_pages(ocr_client, model_name, images, use_preprocess=use_pre,
                                      progress=lambda v, t: prog.progress(v, text=t))
            except Exception as e:
                st.error(f"OCR step failed: {e}")
                st.info("Check your API key and model name, or switch Input to 'Paste text (skip OCR)'.")
                st.stop()
        else:
            raw_pages = [p.strip() for p in pasted.split("\n---\n") if p.strip()]

        judge_client = make_client(token)
        segs = structure_answers(raw_pages, {int(k) for k in rubric})
        embedder = load_embedder(judge_client) if use_emb else None
        with st.spinner("Scoring..."):
            rows = evaluate(judge_client, model_name, rubric, segs, embedder, w_llm)
    except Exception as e:
        st.error(f"Scoring step failed: {e}")
        st.info("Check your API key and model name (see ai.google.dev for current models).")
        st.stop()

    st.session_state.update(images=images, raw_pages=raw_pages, results=pd.DataFrame(rows))

if "results" in st.session_state:
    df = st.session_state["results"]
    tab1, tab2, tab3 = st.tabs(["Results", "Pages & text", "Needs human review"])

    with tab1:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total", f"{df['score'].sum():g} / {df['max_score'].sum():g}")
        c2.metric("Low-confidence answers", int((df["confidence"] == "low").sum()))
        if df["key_score"].notna().all():
            c3.metric("Mean abs. error vs key", f"{(df['score'] - df['key_score']).abs().mean():.2f}")
        color = {"high": "#d4edda", "medium": "#fff3cd", "low": "#f8d7da"}
        st.dataframe(
            df.drop(columns=["extracted_text"]).style.map(
                lambda v: f"background-color: {color.get(v, '')}", subset=["confidence"]),
            use_container_width=True,
        )
        out = df[["question_no", "extracted_text", "score", "max_score", "key_score", "confidence", "reason"]]
        d1, d2 = st.columns(2)
        d1.download_button("Download JSON", out.to_json(orient="records", indent=2), "output.json", "application/json")
        d2.download_button("Download CSV", out.to_csv(index=False), "output.csv", "text/csv")

    with tab2:
        imgs = st.session_state["images"]
        for i, txt in enumerate(st.session_state["raw_pages"], 1):
            a, b = st.columns(2)
            if i <= len(imgs):
                a.image(imgs[i - 1], caption=f"Page {i}", use_container_width=True)
            b.text_area(f"Text page {i}", txt, height=300, key=f"ocr{i}")

    with tab3:
        low = df[df["confidence"] != "high"]
        if low.empty:
            st.success("All answers are high confidence.")
        for _, r in low.iterrows():
            with st.expander(f"Q{r.question_no} · {r.confidence.upper()} · {r.score}/{r.max_score} · {r.reason}"):
                st.code(r.extracted_text or "(empty)")
                st.caption(f"LLM: {r.llm_score} | Embedding: {r.embedding_score} | Note: {r.llm_note}")