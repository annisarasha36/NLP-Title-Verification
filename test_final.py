import numpy as np

from nlp_engine import NLPEngine


print("=== FINAL NLP AGENT TEST ===")

engine = NLPEngine(local_files_only=True)

methods = [
    "Full Title",
    "Research Focus",
    "Hybrid"
]

title_1 = engine.references.iloc[0]["Judul"]
title_2 = engine.references.iloc[1]["Judul"]


# TEST 1 - Reference dataset
assert len(engine.references) == 100
assert engine.references["id"].is_unique

print("\nReference Dataset: PASS")


# TEST 2 - Identical titles
for method in methods:

    result = engine.compare_titles(
        title_1,
        title_1,
        method=method
    )

    assert np.isclose(
        result["similarity"],
        1.0,
        atol=1e-5
    )

    assert result["prediction"] == 1

print("Identical Title Test: PASS")


# TEST 3 - Similarity retrieval
for method in methods:

    result = engine.search_titles(
        title_1,
        method=method,
        top_k=100
    )

    results = result["results"]

    assert result["total_references"] == 100
    assert len(results) == 100
    assert results["id"].is_unique

    assert results[
        "cosine_similarity"
    ].is_monotonic_decreasing

    assert results[
        "cosine_similarity"
    ].between(-1, 1).all()

    assert result["similar_count"] == (
        results["prediction"].sum()
    )

print("Similarity Retrieval: PASS")
print("Ranking Consistency: PASS")


# TEST 4 - Comparison symmetry
for method in methods:

    result_ab = engine.compare_titles(
        title_1,
        title_2,
        method=method
    )

    result_ba = engine.compare_titles(
        title_2,
        title_1,
        method=method
    )

    assert np.isclose(
        result_ab["similarity"],
        result_ba["similarity"],
        atol=1e-5
    )

print("Comparison Symmetry: PASS")


# TEST 5 - Invalid input
def expect_value_error(function, *args, **kwargs):

    try:
        function(*args, **kwargs)

    except ValueError:
        return

    raise AssertionError(
        "Invalid input was not rejected."
    )


expect_value_error(
    engine.search_titles,
    ""
)

expect_value_error(
    engine.search_titles,
    "     "
)

expect_value_error(
    engine.compare_titles,
    title_1,
    ""
)

print("Empty Input Validation: PASS")


# TEST 6 - Input length validation
long_title = (
    "penelitian " * (engine.max_length + 10)
)

expect_value_error(
    engine.search_titles,
    long_title,
    method="Full Title"
)

print("Long Input Validation: PASS")

print("\n=== ALL FINAL NLP AGENT TESTS: PASS ===")