import tempfile
from pathlib import Path

import streamlit as st

from src.inference.predictor import Predictor
from src.utils.config import load_config


@st.cache_resource
def load_predictor(ckpt_path: str, config_path: str) -> Predictor:
    cfg = load_config(Path(config_path))
    return Predictor(Path(ckpt_path), cfg)


def main() -> None:
    st.title("Real vs. Synthetic Voice Detection")
    st.write("Lokale Demo zur Erkennung von **realer** vs. **synthetischer** Sprache.")

    with st.sidebar:
        st.header("Konfiguration")
        default_config = "configs/base.yaml"
        default_ckpt = "outputs/base_run/best.pt"
        config_path = st.text_input("Config-Pfad", value=default_config)
        ckpt_path = st.text_input("Checkpoint-Pfad", value=default_ckpt)

    uploaded_file = st.file_uploader("Audiodatei hochladen", type=["wav", "flac", "ogg"])

    if uploaded_file is not None:
        st.audio(uploaded_file, format="audio/wav")

    col1, col2 = st.columns(2)
    with col1:
        predict_clicked = st.button("Predict", type="primary")

    if predict_clicked:
        if uploaded_file is None:
            st.warning("Bitte zuerst eine Audiodatei hochladen.")
            return

        ckpt = Path(ckpt_path)
        if not ckpt.exists():
            st.error(f"Checkpoint nicht gefunden: {ckpt}")
            return

        cfg_path = Path(config_path)
        if not cfg_path.exists():
            st.error(f"Config nicht gefunden: {cfg_path}")
            return

        with st.spinner("Lade Modell und führe Inferenz aus..."):
            predictor = load_predictor(str(ckpt), str(cfg_path))

            # Temporäre Datei für Predictor
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
                tmp.write(uploaded_file.getbuffer())
                tmp.flush()
                result = predictor.predict_file(Path(tmp.name))

        prob = result["prob_synthetic"]
        label = result["label"]
        model_version = result.get("model_version", "unknown")

        label_str = "synthetic" if label == 1 else "real"
        st.markdown(f"**Probability (synthetic):** `{prob:.4f}`")
        st.markdown(f"**Label:** `{label_str}` (0=real, 1=synthetic)")
        st.markdown(f"**Model-Version:** `{model_version}`")


if __name__ == "__main__":
    main()


