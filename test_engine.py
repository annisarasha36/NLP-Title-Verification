import numpy as np

from nlp_engine import NLPEngine


def cosine_score(a, b):

    return float(
        np.dot(a, b) /
        (np.linalg.norm(a) * np.linalg.norm(b))
    )


print("=== LOADING NLP ENGINE V2 ===")

engine = NLPEngine()

print("\nModel:", engine.model_name)
print("Device:", engine.device)
print("Default method:", engine.default_method)
print("Reference titles:", len(engine.references))

print("\n=== EMBEDDING CONSISTENCY TEST ===")

sample_indices = [0, 49, 99]

for index in sample_indices:

    title = engine.references.iloc[index]["Judul"]

    prepared = engine.prepare_title(title)

    embeddings = engine.embed_texts([
        prepared["full_title"],
        prepared["research_focus"]
    ])

    full_score = cosine_score(
        embeddings[0],
        engine.ref_full[index]
    )

    focus_score = cosine_score(
        embeddings[1],
        engine.ref_focus[index]
    )

    print("\nReference ID:",
          engine.references.iloc[index]["id"])

    print("Original Title:", title)

    print("Research Focus:",
          prepared["research_focus"])

    print("Embedding shape:", embeddings.shape)

    print("Full Title consistency:",
          round(full_score, 6))

    print("Research Focus consistency:",
          round(focus_score, 6))

    assert embeddings.shape == (2, 768)

    assert full_score >= 0.99999
    assert focus_score >= 0.99999

    print("Status: PASS")

print("\nLOCAL NLP ENGINE V2 TEST: PASS")