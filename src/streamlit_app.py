import pandas as pd
import streamlit as st

from pathlib import Path
import sys,os 
ROOT_DIR = Path(__file__).resolve().parents[1]
print(f"ROOT_DIR: {ROOT_DIR}\n")

sys.path.append(str(ROOT_DIR))
from config.config_script import LABEL2ID, WEIGHT_MAP_BERT
from src.inference import MTLInference

st.set_page_config(page_title="Telemedicine Review Classifier", page_icon="💬")
st.title("Telemedicine Review Classifier")
st.write(
    "Enter an Indonesian telemedicine review to predict its sentiment and "
    "review weight."
)

@st.cache_resource(show_spinner="Loading IndoBERT model...")
def load_model():
    return MTLInference().setup()

def show_probability_chart(container, probabilities, title):
    chart_data = pd.DataFrame(
        {
            "Class": list(probabilities),
            "Probability (%)": [
                probability * 100 for probability in probabilities.values()
            ],
        }
    )
    container.subheader(title)
    container.bar_chart(
        chart_data,
        x="Class",
        y="Probability (%)",
        horizontal=True,
        sort=False,
        height=240,
    )


review = st.text_area(
    "Review",
    placeholder="Contoh: Aplikasinya mudah digunakan dan dokternya ramah.",
    height=140,
)

if st.button("Predict", type="primary"):
    if not review.strip():
        st.warning("Enter a review first.")
    else:
        model = load_model()
        result = model.predict(pd.DataFrame({"review": [review]})).iloc[0]

        sentiment_labels = {
            label: result[f"probability_{label}"]
            for label in LABEL2ID
        }
        weight_labels = {
            label: result[f"weight_probability_{label}"]
            for label in WEIGHT_MAP_BERT
        }

        sentiment_column, weight_column = st.columns(2)
        with sentiment_column:
            st.metric(
                "Predicted sentiment",
                result["predicted_sentiment"],
                f"{result['predicted_sentiment_probability']:.1%}",
            )
            show_probability_chart(
                sentiment_column,
                sentiment_labels,
                "Sentiment probabilities",
            )

        with weight_column:
            st.metric(
                "Predicted review weight",
                result["predicted_weight"],
                f"{result['predicted_weight_probability']:.1%}",
            )
            show_probability_chart(
                weight_column,
                weight_labels,
                "Weight probabilities",
            )

        st.caption(
            "Probabilities are softmax scores. They sum to 100% per task, "
            "but are not calibrated confidence estimates."
        )
