import streamlit as st
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

# ---------- CONFIG ----------
# You can switch to another NER model if you like:
# e.g. "dslim/bert-base-NER", "kamalkraj/bioBERT-NER", etc.
MODEL_NAME = "dslim/bert-base-NER"   # generic; good enough to show concept

# ---------- LOAD MODEL ----------
@st.cache_resource
def load_ner_pipeline():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForTokenClassification.from_pretrained(MODEL_NAME)
    ner = pipeline(
        "ner",
        model=model,
        tokenizer=tokenizer,
        aggregation_strategy="simple"  # groups sub-tokens into full words
    )
    return ner

ner_pipeline = load_ner_pipeline()

# ---------- STREAMLIT UI ----------
st.set_page_config(page_title="Medical NER Demo", layout="wide")
st.title("🩺 Medical Named Entity Recognition (NER)")
st.write(
    """
    This demo extracts important **medical entities** (like diseases, drugs, tests, body parts)
    from clinical text using a Transformer-based NER model.
    """
)

# Input type: text box or file upload
mode = st.radio("Input Mode", ["Type/Paste Text", "Upload .txt File"])

text = ""

if mode == "Type/Paste Text":
    example = (
        "The patient was diagnosed with pneumonia and started on amoxicillin 500mg "
        "twice daily. A CT scan of the chest was also recommended."
    )
    text = st.text_area(
        "Enter clinical text below:",
        value=example,
        height=200
    )
else:
    uploaded = st.file_uploader("Upload a plain text (.txt) file", type=["txt"])
    if uploaded is not None:
        text = uploaded.read().decode("utf-8")

if st.button("Run NER") and text.strip():
    with st.spinner("Analyzing text..."):
        entities = ner_pipeline(text)

    st.subheader("Detected Entities")
    if not entities:
        st.info("No entities detected.")
    else:
        # Show as a table
        st.table([
            {
                "Entity": ent["word"],
                "Label": ent["entity_group"],
                "Score": f"{ent['score']:.3f}",
                "Start": ent["start"],
                "End": ent["end"]
            }
            for ent in entities
        ])

        # ---------- HIGHLIGHTED TEXT VIEW ----------
        st.subheader("Text with Highlighted Entities")

        # Assign a colour to each entity type
        label_colors = {}
        color_palette = [
            "#ffcccb", "#ccffcc", "#cce5ff", "#fff3cd",
            "#e2ccff", "#ffd6e0", "#d4f1f4", "#fce1ff"
        ]

        for ent in entities:
            label = ent["entity_group"]
            if label not in label_colors:
                label_colors[label] = color_palette[len(label_colors) % len(color_palette)]

        # Build HTML with spans
        html = ""
        last_idx = 0
        for ent in entities:
            start = ent["start"]
            end = ent["end"]
            label = ent["entity_group"]
            color = label_colors[label]

            # Add text before the entity
            html += text[last_idx:start].replace("\n", "<br>")

            # Add the entity span
            entity_text = text[start:end]
            html += (
                f"<span style='background-color:{color}; padding:2px; "
                f"border-radius:3px; margin:1px;'>"
                f"{entity_text} "
                f"<span style='font-size:0.8em; font-weight:bold;'>[{label}]</span>"
                f"</span>"
            )
            last_idx = end

        # Remaining text after last entity
        html += text[last_idx:].replace("\n", "<br>")

        st.markdown(
            f"<div style='line-height:1.7; font-size:1.05rem;'>{html}</div>",
            unsafe_allow_html=True
        )
else:
    st.info("Enter some clinical text or upload a file, then click **Run NER**.")
