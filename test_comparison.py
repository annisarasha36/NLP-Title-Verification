import numpy as np

from nlp_engine import NLPEngine

engine = NLPEngine()

title_1 = (
    "KLASIFIKASI JENIS SAMPAH RUMAH TANGGA "
    "MENGGUNAKAN METODE CONVOLUTIONAL "
    "NEURAL NETWORK (CNN)"
)

title_2 = (
    "Klasifikasi Jenis Jerawat Menggunakan "
    "Convolutional Neural Network dengan "
    "Arsitektur EfficientNet"
)

methods = [
    "Full Title",
    "Research Focus",
    "Hybrid"
]

print("=== DIRECT TITLE COMPARISON TEST ===")

print("\nTitle 1:", title_1)
print("Title 2:", title_2)

for method in methods:

    result = engine.compare_titles(
        title_1,
        title_2,
        method=method
    )

    print("\n" + "=" * 70)

    print("Method:", method)

    print("Focus 1:", result["focus_1"])
    print("Focus 2:", result["focus_2"])

    print("Similarity:",
          round(result["similarity"], 6))

    print("Threshold:", result["threshold"])
    print("Prediction:", result["prediction"])
    print("Status:", result["status"])

    # Bandingkan dengan hasil retrieval
    retrieval = engine.search_titles(
        title_1,
        method=method,
        top_k=100
    )

    reference_match = retrieval["results"][
        retrieval["results"]["Judul"] == title_2
    ]

    assert not reference_match.empty

    retrieval_score = reference_match.iloc[0][
        "cosine_similarity"
    ]

    assert np.isclose(
        result["similarity"],
        retrieval_score,
        atol=1e-5
    )

    print("Retrieval consistency: PASS")

print("\nDIRECT TITLE COMPARISON TEST: PASS")
print("\n=== IDENTICAL TITLE TEST ===")

for method in methods:

    result = engine.compare_titles(
        title_1,
        title_1,
        method=method
    )

    print(
        method,
        "| Similarity:",
        round(result["similarity"], 6)
    )

    assert np.isclose(
        result["similarity"],
        1.0,
        atol=1e-5
    )

    assert result["prediction"] == 1

print("\nIDENTICAL TITLE TEST: PASS")