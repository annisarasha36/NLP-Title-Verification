import numpy as np

from nlp_engine import NLPEngine


engine = NLPEngine()

# Pengujian menggunakan judul yang ada di database
query = (
    "KLASIFIKASI JENIS SAMPAH RUMAH TANGGA "
    "MENGGUNAKAN METODE CONVOLUTIONAL "
    "NEURAL NETWORK (CNN)"
)

methods = [
    "Full Title",
    "Research Focus",
    "Hybrid"
]

print("=== SIMILARITY RETRIEVAL TEST ===")

print("\nQuery:")
print(query)

for method in methods:

    result = engine.search_titles(
        title=query,
        method=method,
        top_k=5
    )

    print("\n" + "=" * 80)

    print("Method:", result["method"])

    print("Research Focus:",
          result["research_focus"])

    print("Threshold:", result["threshold"])

    print("Highest similarity:",
          round(result["highest_similarity"], 4))

    print("Similar references:",
          result["similar_count"],
          "of",
          result["total_references"])

    print("Status:", result["status"])

    print("\nTop 5 Results:")

    print(
        result["results"][
            [
                "rank",
                "Judul",
                "cosine_similarity",
                "status"
            ]
        ].to_string(index=False)
    )

    assert result["total_references"] == 100

    assert np.isclose(
        result["highest_similarity"],
        1.0,
        atol=1e-5
    )

    assert len(result["results"]) == 5

    print("\nRETRIEVAL TEST: PASS")

print("\nALL RETRIEVAL TESTS: PASS")