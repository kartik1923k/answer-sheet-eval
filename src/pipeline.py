
# """Pipeline (Hugging Face Inference API): Preprocess -> OCR (VLM) -> Structure -> Score -> Confidence
# No torch / OpenCV / PyMuPDF needed, so it works on locked-down machines."""
# import base64
# import io
# import json
# import re

# from PIL import Image, ImageFilter, ImageOps

# DEFAULT_RUBRIC = {
#     "1": {
#         "question": "Define photosynthesis.",
#         "max_marks": 3,
#         "model_answer": "Photosynthesis is the process by which green plants use sunlight, water and carbon dioxide to make glucose and release oxygen.",
#         "key_points": [
#             {"point": "Occurs in green plants/chlorophyll using sunlight", "marks": 1},
#             {"point": "Uses water and carbon dioxide", "marks": 1},
#             {"point": "Produces glucose and oxygen", "marks": 1},
#         ],
#         "expected_score": 3,
#     },
#     "2": {
#         "question": "Explain the water cycle.",
#         "max_marks": 5,
#         "model_answer": "Water evaporates from oceans and land, rises and condenses into clouds, falls as precipitation, and flows back via runoff and groundwater.",
#         "key_points": [
#             {"point": "Evaporation", "marks": 1},
#             {"point": "Condensation / cloud formation", "marks": 1},
#             {"point": "Precipitation", "marks": 1},
#             {"point": "Runoff / collection", "marks": 1},
#             {"point": "Cycle is continuous", "marks": 1},
#         ],
#         "expected_score": 4,
#     },
#     "3": {
#         "question": "Name any two renewable energy sources.",
#         "max_marks": 2,
#         "model_answer": "Solar and wind energy (also hydro, geothermal, biomass).",
#         "key_points": [
#             {"point": "First valid source", "marks": 1},
#             {"point": "Second valid source", "marks": 1},
#         ],
#         "expected_score": 2,
#     },
# }

# EXTRACT_PROMPT = """Transcribe this handwritten exam answer sheet page exactly.
# Rules:
# - Keep question numbers as written (e.g. "Q1", "2.", "Ans 3") at the start of their line.
# - Wrap crossed-out text as [STRIKE: text].
# - Replace each diagram with [DIAGRAM: short description].
# - Use [?] for each illegible word. Do not guess wildly.
# - Include margin notes as [MARGIN: text].
# - Do not correct spelling or grammar. Output only the transcription."""


# # ---------- Hugging Face helpers ----------
# def make_client(token: str, provider: str = "auto"):
#     from huggingface_hub import InferenceClient
#     return InferenceClient(provider=provider, api_key=token)


# def _llm(client, model, content, max_tokens=1000):
#     r = client.chat_completion(
#         model=model,
#         messages=[{"role": "user", "content": content}],
#         max_tokens=max_tokens,
#         temperature=0.1,
#     )
#     return r.choices[0].message.content or ""


# def _parse_json(text):
#     m = re.search(r"\{.*\}", text, re.S)
#     try:
#         return json.loads(m.group(0)) if m else {}
#     except json.JSONDecodeError:
#         return {}


# class HFEmbedder:
#     """Semantic similarity through the HF API (no local torch)."""

#     def __init__(self, client, model="sentence-transformers/all-MiniLM-L6-v2"):
#         self.client, self.model = client, model

#     def similarity(self, a: str, b: str):
#         try:
#             s = self.client.sentence_similarity(a, other_sentences=[b], model=self.model)
#             return float(s[0])
#         except Exception:
#             return None


# def load_embedder(client=None, model="sentence-transformers/all-MiniLM-L6-v2"):
#     return HFEmbedder(client, model) if client is not None else None


# # ---------- 0. Load + preprocess ----------
# def image_from_bytes(data: bytes, filename: str = ""):
#     """Bytes -> list of PIL images (PDFs expand to one image per page)."""
#     if filename.lower().endswith(".pdf"):
#         try:
#             import fitz  # PyMuPDF, imported lazily because it may be blocked
#         except Exception:
#             raise RuntimeError("PDF support is blocked on this machine. Upload PNG/JPG images instead.")
#         doc = fitz.open(stream=data, filetype="pdf")
#         return [
#             Image.open(io.BytesIO(p.get_pixmap(dpi=200).tobytes("png"))).convert("RGB")
#             for p in doc
#         ]
#     return [Image.open(io.BytesIO(data)).convert("RGB")]


# def preprocess(img: Image.Image) -> Image.Image:
#     """Grayscale -> denoise -> auto-contrast (Pillow only)."""
#     g = ImageOps.grayscale(img)
#     g = g.filter(ImageFilter.MedianFilter(3))
#     g = ImageOps.autocontrast(g, cutoff=1)
#     out = g.convert("RGB")
#     out.thumbnail((1600, 1600))
#     return out


# def _data_url(img: Image.Image) -> str:
#     buf = io.BytesIO()
#     img.save(buf, format="JPEG", quality=85)
#     return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# # ---------- 1. Extract ----------
# def ocr_pages(client, model, images, use_preprocess=True, progress=None):
#     out = []
#     for i, img in enumerate(images):
#         img = preprocess(img) if use_preprocess else img
#         content = [
#             {"type": "image_url", "image_url": {"url": _data_url(img)}},
#             {"type": "text", "text": EXTRACT_PROMPT},
#         ]
#         out.append(_llm(client, model, content, max_tokens=2000).strip())
#         if progress:
#             progress((i + 1) / len(images), f"Extracted page {i + 1}/{len(images)}")
#     return out


# # ---------- 2. Structure ----------
# Q_PAT = re.compile(
#     r"(?im)^\s*(?:(?:q(?:uestion)?|ans(?:wer)?)\.?\s*(\d{1,2})\b[\.\):\-]?|(\d{1,2})[\.\)])\s*"
# )


# def structure_answers(page_texts, valid_qs):
#     """Split by question number. Text before the first marker on a later page
#     is attached to the previous question (spillover)."""
#     ans = {q: {"text": "", "pages": [], "spill": False, "start": None} for q in valid_qs}
#     current = None

#     def add(q, chunk, pi):
#         if not chunk:
#             return
#         a = ans[q]
#         a["text"] += ("\n" if a["text"] else "") + chunk
#         if pi not in a["pages"]:
#             a["pages"].append(pi)
#         if a["start"] is None:
#             a["start"] = pi
#         elif pi != a["start"]:
#             a["spill"] = True

#     for pi, txt in enumerate(page_texts, 1):
#         ms = [m for m in Q_PAT.finditer(txt) if int(m.group(1) or m.group(2)) in valid_qs]
#         if not ms:
#             if current is not None:
#                 add(current, txt.strip(), pi)
#             continue
#         if current is not None:
#             add(current, txt[: ms[0].start()].strip(), pi)
#         for i, m in enumerate(ms):
#             q = int(m.group(1) or m.group(2))
#             end = ms[i + 1].start() if i + 1 < len(ms) else len(txt)
#             current = q
#             add(q, txt[m.end():end].strip(), pi)
#     return ans


# # ---------- 3. Score ----------
# def _clean(text):
#     text = re.sub(r"\[STRIKE:.*?\]", "", text, flags=re.S)
#     m = re.search(r"(?im)^\s*ans(?:wer)?\s*[:=>\-\)]*\s*", text)  # drop question text before "Ans"
#     if m:
#         text = text[m.end():]
#     return text.strip()


# def _llm_score(client, model, rubric, answer):
#     pts = "\n".join(f"- {p['point']} ({p['marks']} marks)" for p in rubric["key_points"])
#     prompt = f"""You are a strict but fair exam evaluator. Grade by MEANING, not keyword overlap.
# A correct answer phrased differently deserves full marks. Ignore spelling errors.
# [DIAGRAM: ...] describes a drawing; credit it only if the rubric needs a diagram.
# [?] marks an illegible word; do not penalise it unless the point cannot be verified.

# Question: {rubric['question']}
# Model answer: {rubric['model_answer']}
# Rubric (max {rubric['max_marks']}):
# {pts}

# Student answer:
# \"\"\"{answer}\"\"\"

# Return ONLY JSON: {{"points":[{{"point":"...","awarded":0,"max":0}}],"total":0,"note":"one line"}}"""
#     out = _parse_json(_llm(client, model, prompt, max_tokens=600))
#     parsed_ok = "total" in out
#     try:
#         total = float(out.get("total", 0))
#     except (TypeError, ValueError):
#         total, parsed_ok = 0.0, False
#     return min(max(total, 0), rubric["max_marks"]), out, parsed_ok


# def _embed_score(embedder, rubric, answer):
#     if embedder is None or not answer.strip():
#         return None
#     sim = embedder.similarity(answer, rubric["model_answer"])
#     return None if sim is None else max(0.0, sim) * rubric["max_marks"]


# # ---------- 4. Confidence ----------
# def _confidence(raw, answer, spill, llm_s, emb_s, max_marks, parsed_ok):
#     reasons, level = [], 0  # 0 high, 1 medium, 2 low
#     words = len(re.findall(r"\w+", answer))
#     illegible = raw.count("[?]")
#     strikes = len(re.findall(r"\[STRIKE:", raw))

#     if words < 4:
#         level, reasons = 2, ["answer empty or very short"]
#     if not parsed_ok and words >= 4:
#         level = max(level, 2); reasons.append("judge output could not be parsed")
#     if illegible >= 4 or (words and illegible / words > 0.15):
#         level = max(level, 2); reasons.append(f"{illegible} illegible words")
#     elif illegible:
#         level = max(level, 1); reasons.append(f"{illegible} illegible word(s)")
#     if emb_s is not None:
#         gap = abs(llm_s - emb_s) / max_marks
#         if gap > 0.4:
#             level = max(level, 2); reasons.append("LLM and embedding scores strongly disagree")
#         elif gap > 0.25:
#             level = max(level, 1); reasons.append("LLM and embedding scores differ")
#     if spill:
#         level = max(level, 1); reasons.append("answer spans multiple pages")
#     if strikes >= 2:
#         level = max(level, 1); reasons.append(f"{strikes} crossed-out sections")
#     if "[DIAGRAM" in raw:
#         level = max(level, 1); reasons.append("contains diagram (not scored visually)")

#     label = ["high", "medium", "low"][level]
#     return label, "; ".join(reasons[:2]) if reasons else "clean extraction and scores agree"


# # ---------- Evaluate ----------
# def evaluate(client, model, rubric, segs, embedder=None, w_llm=0.7):
#     rows = []
#     for q in sorted(int(k) for k in rubric):
#         r = rubric[str(q)]
#         raw = segs[q]["text"]
#         ans = _clean(raw)
#         if ans:
#             l_s, detail, ok = _llm_score(client, model, r, ans)
#             e_s = _embed_score(embedder, r, ans)
#         else:
#             l_s, detail, ok, e_s = 0.0, {"note": "no answer found"}, True, None
#         final = l_s if e_s is None else w_llm * l_s + (1 - w_llm) * e_s
#         final = round(final * 2) / 2
#         label, reason = _confidence(raw, ans, segs[q]["spill"], l_s, e_s, r["max_marks"], ok)
#         rows.append({
#             "question_no": q,
#             "extracted_text": raw,
#             "pages": ",".join(map(str, segs[q]["pages"])),
#             "score": final,
#             "max_score": r["max_marks"],
#             "llm_score": round(l_s, 2),
#             "embedding_score": None if e_s is None else round(e_s, 2),
#             "key_score": r.get("expected_score"),
#             "confidence": label,
#             "reason": reason,
#             "llm_note": detail.get("note", ""),
#         })
#     return rows
"""Pipeline (Hugging Face Inference API): Preprocess -> OCR (VLM) -> Structure -> Score -> Confidence
No torch / OpenCV / PyMuPDF needed, so it works on locked-down machines."""
import base64
import io
import json
import re

from PIL import Image, ImageFilter, ImageOps

DEFAULT_RUBRIC = {
    "1": {
        "question": "Define photosynthesis.",
        "max_marks": 3,
        "model_answer": "Photosynthesis is the process by which green plants use sunlight, water and carbon dioxide to make glucose and release oxygen.",
        "key_points": [
            {"point": "Occurs in green plants/chlorophyll using sunlight", "marks": 1},
            {"point": "Uses water and carbon dioxide", "marks": 1},
            {"point": "Produces glucose and oxygen", "marks": 1},
        ],
        "expected_score": 3,
    },
    "2": {
        "question": "Explain the water cycle.",
        "max_marks": 5,
        "model_answer": "Water evaporates from oceans and land, rises and condenses into clouds, falls as precipitation, and flows back via runoff and groundwater.",
        "key_points": [
            {"point": "Evaporation", "marks": 1},
            {"point": "Condensation / cloud formation", "marks": 1},
            {"point": "Precipitation", "marks": 1},
            {"point": "Runoff / collection", "marks": 1},
            {"point": "Cycle is continuous", "marks": 1},
        ],
        "expected_score": 4,
    },
    "3": {
        "question": "Name any two renewable energy sources.",
        "max_marks": 2,
        "model_answer": "Solar and wind energy (also hydro, geothermal, biomass).",
        "key_points": [
            {"point": "First valid source", "marks": 1},
            {"point": "Second valid source", "marks": 1},
        ],
        "expected_score": 2,
    },
}

EXTRACT_PROMPT = """Transcribe this handwritten exam answer sheet page exactly.
Rules:
- Keep question numbers as written (e.g. "Q1", "2.", "Ans 3") at the start of their line.
- Wrap crossed-out text as [STRIKE: text].
- Replace each diagram with [DIAGRAM: short description].
- Use [?] for each illegible word. Do not guess wildly.
- Include margin notes as [MARGIN: text].
- Do not correct spelling or grammar. Output only the transcription."""


# ---------- Gemini REST helpers (requests only, no heavy SDK) ----------
import time

import requests

API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"


class GeminiClient:
    def __init__(self, api_key: str):
        self.api_key = api_key


def make_client(token: str, provider: str = ""):
    return GeminiClient(token)


def _to_parts(content):
    if isinstance(content, str):
        return [{"text": content}]
    parts = []
    for c in content:
        if c["type"] == "text":
            parts.append({"text": c["text"]})
        elif c["type"] == "image_url":
            url = c["image_url"]["url"]  # data:image/jpeg;base64,XXXX
            mime = url.split(";")[0].split(":")[1]
            parts.append({"inline_data": {"mime_type": mime, "data": url.split(",", 1)[1]}})
    return parts


def _llm(client, model, content, max_tokens=1000, json_mode=False):
    body = {
        "contents": [{"role": "user", "parts": _to_parts(content)}],
        "generationConfig": {"temperature": 0.1, "maxOutputTokens": max(max_tokens, 4096)},
    }
    if json_mode:
        body["generationConfig"]["responseMimeType"] = "application/json"
    url = f"{API_ROOT}/{model}:generateContent"
    last = None
    for attempt in range(3):
        r = requests.post(url, params={"key": client.api_key}, json=body, timeout=120)
        if r.status_code in (429, 500, 503):
            last = r.text
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code != 200:
            raise RuntimeError(f"Gemini API error {r.status_code}: {r.text[:400]}")
        data = r.json()
        try:
            return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
        except (KeyError, IndexError):
            raise RuntimeError(f"Empty/blocked response: {str(data)[:400]}")
    raise RuntimeError(f"Gemini API busy/rate-limited: {str(last)[:300]}")


def _parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


def load_embedder(client=None, model=None):
    """Embeddings not used in the Gemini version (LLM-only scoring)."""
    return None


# ---------- 0. Load + preprocess ----------
def image_from_bytes(data: bytes, filename: str = ""):
    """Bytes -> list of PIL images (PDFs expand to one image per page)."""
    if filename.lower().endswith(".pdf"):
        try:
            import fitz  # PyMuPDF, imported lazily because it may be blocked
        except Exception:
            raise RuntimeError("PDF support is blocked on this machine. Upload PNG/JPG images instead.")
        doc = fitz.open(stream=data, filetype="pdf")
        return [
            Image.open(io.BytesIO(p.get_pixmap(dpi=200).tobytes("png"))).convert("RGB")
            for p in doc
        ]
    return [Image.open(io.BytesIO(data)).convert("RGB")]


def preprocess(img: Image.Image) -> Image.Image:
    """Grayscale -> denoise -> auto-contrast (Pillow only)."""
    g = ImageOps.grayscale(img)
    g = g.filter(ImageFilter.MedianFilter(3))
    g = ImageOps.autocontrast(g, cutoff=1)
    out = g.convert("RGB")
    out.thumbnail((1600, 1600))
    return out


def _data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ---------- 1. Extract ----------
def ocr_pages(client, model, images, use_preprocess=True, progress=None):
    out = []
    for i, img in enumerate(images):
        img = preprocess(img) if use_preprocess else img
        content = [
            {"type": "image_url", "image_url": {"url": _data_url(img)}},
            {"type": "text", "text": EXTRACT_PROMPT},
        ]
        out.append(_llm(client, model, content, max_tokens=2000).strip())
        if progress:
            progress((i + 1) / len(images), f"Extracted page {i + 1}/{len(images)}")
    return out


# ---------- 2. Structure ----------
Q_PAT = re.compile(
    r"(?im)^\s*(?:(?:q(?:uestion)?|ans(?:wer)?)\.?\s*(\d{1,2})\b[\.\):\-]?|(\d{1,2})[\.\)])\s*"
)


def structure_answers(page_texts, valid_qs):
    """Split by question number. Text before the first marker on a later page
    is attached to the previous question (spillover)."""
    ans = {q: {"text": "", "pages": [], "spill": False, "start": None} for q in valid_qs}
    current = None

    def add(q, chunk, pi):
        if not chunk:
            return
        a = ans[q]
        a["text"] += ("\n" if a["text"] else "") + chunk
        if pi not in a["pages"]:
            a["pages"].append(pi)
        if a["start"] is None:
            a["start"] = pi
        elif pi != a["start"]:
            a["spill"] = True

    for pi, txt in enumerate(page_texts, 1):
        ms = [m for m in Q_PAT.finditer(txt) if int(m.group(1) or m.group(2)) in valid_qs]
        if not ms:
            if current is not None:
                add(current, txt.strip(), pi)
            continue
        if current is not None:
            add(current, txt[: ms[0].start()].strip(), pi)
        for i, m in enumerate(ms):
            q = int(m.group(1) or m.group(2))
            end = ms[i + 1].start() if i + 1 < len(ms) else len(txt)
            current = q
            add(q, txt[m.end():end].strip(), pi)
    return ans


# ---------- 3. Score ----------
def _clean(text):
    text = re.sub(r"\[STRIKE:.*?\]", "", text, flags=re.S)
    m = re.search(r"(?im)^\s*ans(?:wer)?\s*[:=>\-\)]*\s*", text)  # drop question text before "Ans"
    if m:
        text = text[m.end():]
    return text.strip()


def _llm_score(client, model, rubric, answer):
    pts = "\n".join(f"- {p['point']} ({p['marks']} marks)" for p in rubric["key_points"])
    prompt = f"""You are a strict but fair exam evaluator. Grade by MEANING, not keyword overlap.
A correct answer phrased differently deserves full marks. Ignore spelling errors.
[DIAGRAM: ...] describes a drawing; credit it only if the rubric needs a diagram.
[?] marks an illegible word; do not penalise it unless the point cannot be verified.

Question: {rubric['question']}
Model answer: {rubric['model_answer']}
Rubric (max {rubric['max_marks']}):
{pts}

Student answer:
\"\"\"{answer}\"\"\"

Return ONLY JSON: {{"points":[{{"point":"...","awarded":0,"max":0}}],"total":0,"note":"one line"}}"""
    out = _parse_json(_llm(client, model, prompt, max_tokens=600, json_mode=True))
    parsed_ok = "total" in out
    try:
        total = float(out.get("total", 0))
    except (TypeError, ValueError):
        total, parsed_ok = 0.0, False
    return min(max(total, 0), rubric["max_marks"]), out, parsed_ok


def _embed_score(embedder, rubric, answer):
    if embedder is None or not answer.strip():
        return None
    sim = embedder.similarity(answer, rubric["model_answer"])
    return None if sim is None else max(0.0, sim) * rubric["max_marks"]


# ---------- 4. Confidence ----------
def _confidence(raw, answer, spill, llm_s, emb_s, max_marks, parsed_ok):
    reasons, level = [], 0  # 0 high, 1 medium, 2 low
    words = len(re.findall(r"\w+", answer))
    illegible = raw.count("[?]")
    strikes = len(re.findall(r"\[STRIKE:", raw))

    if words < 4:
        level, reasons = 2, ["answer empty or very short"]
    if not parsed_ok and words >= 4:
        level = max(level, 2); reasons.append("judge output could not be parsed")
    if illegible >= 4 or (words and illegible / words > 0.15):
        level = max(level, 2); reasons.append(f"{illegible} illegible words")
    elif illegible:
        level = max(level, 1); reasons.append(f"{illegible} illegible word(s)")
    if emb_s is not None:
        gap = abs(llm_s - emb_s) / max_marks
        if gap > 0.4:
            level = max(level, 2); reasons.append("LLM and embedding scores strongly disagree")
        elif gap > 0.25:
            level = max(level, 1); reasons.append("LLM and embedding scores differ")
    if spill:
        level = max(level, 1); reasons.append("answer spans multiple pages")
    if strikes >= 2:
        level = max(level, 1); reasons.append(f"{strikes} crossed-out sections")
    if "[DIAGRAM" in raw:
        level = max(level, 1); reasons.append("contains diagram (not scored visually)")

    label = ["high", "medium", "low"][level]
    return label, "; ".join(reasons[:2]) if reasons else "clean extraction and scores agree"


# ---------- Evaluate ----------
def evaluate(client, model, rubric, segs, embedder=None, w_llm=0.7):
    rows = []
    for q in sorted(int(k) for k in rubric):
        r = rubric[str(q)]
        raw = segs[q]["text"]
        ans = _clean(raw)
        if ans:
            l_s, detail, ok = _llm_score(client, model, r, ans)
            e_s = _embed_score(embedder, r, ans)
        else:
            l_s, detail, ok, e_s = 0.0, {"note": "no answer found"}, True, None
        final = l_s if e_s is None else w_llm * l_s + (1 - w_llm) * e_s
        final = round(final * 2) / 2
        label, reason = _confidence(raw, ans, segs[q]["spill"], l_s, e_s, r["max_marks"], ok)
        rows.append({
            "question_no": q,
            "extracted_text": raw,
            "pages": ",".join(map(str, segs[q]["pages"])),
            "score": final,
            "max_score": r["max_marks"],
            "llm_score": round(l_s, 2),
            "embedding_score": None if e_s is None else round(e_s, 2),
            "key_score": r.get("expected_score"),
            "confidence": label,
            "reason": reason,
            "llm_note": detail.get("note", ""),
        })
    return rows