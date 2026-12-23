from pathlib import Path
import json

import torch
import transformers
import numpy as np
import pandas as pd
import sklearn
import streamlit

from preprocessing import extract_research_focus


BASE_DIR = Path(__file__).resolve().parent

print("=== LOCAL ENVIRONMENT CHECK ===")

print("PyTorch      :", torch.__version__)
print("Transformers :", transformers.__version__)
print("NumPy        :", np.__version__)
print("Pandas       :", pd.__version__)
print("Scikit-learn :", sklearn.__version__)
print("Streamlit    :", streamlit.__version__)

print("\n=== LOCAL ASSET CHECK ===")

required_files = [
    "preprocessing.py",
    "configs/model_config.json",
    "data/reference_titles.csv",
    "data/reference_embeddings.npz",
    "evaluation/evaluation_summary.json",
    "evaluation/test_evaluation.csv"
]

for filename in required_files:

    path = BASE_DIR / filename

    assert path.exists(), f"Missing file: {filename}"

    print(f"{filename}: PASS")


# Load configuration
with open(
    BASE_DIR / "configs/model_config.json",
    encoding="utf-8"
) as file:

    config = json.load(file)

selected_method = config["selected_method"]

threshold = config["configurations"][
    selected_method
]["threshold"]


# Load reference titles
df_ref = pd.read_csv(
    BASE_DIR / "data/reference_titles.csv"
)

assert len(df_ref) == 100


# Validate preprocessing
for _, row in df_ref.iterrows():

    focus = extract_research_focus(row["Judul"])

    assert focus == row["research_focus"]


# Validate embeddings
with np.load(
    BASE_DIR / "data/reference_embeddings.npz",
    allow_pickle=False
) as embeddings:

    assert embeddings["ref_full"].shape == (100, 768)

    assert embeddings["ref_focus"].shape == (100, 768)

    assert np.array_equal(
        embeddings["reference_ids"],
        df_ref["id"].to_numpy(dtype=str)
    )

    assert embeddings["model_name"].item() == config["model_name"]

    assert embeddings["pooling"].item() == config["pooling"]

    assert embeddings["max_length"].item() == config["max_length"]


print("\n=== APPLICATION CONFIGURATION ===")

print("Model:", config["model_name"])
print("Selected method:", selected_method)
print("Threshold:", threshold)
print("Reference titles:", len(df_ref))
print("Full embeddings:", (100, 768))
print("Focus embeddings:", (100, 768))

print("\nPreprocessing consistency: PASS")
print("Embedding alignment: PASS")
print("\nLOCAL ASSET VALIDATION: PASS")