from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from transformers import BertTokenizer, AutoModel

from preprocessing import (
    normalize_title,
    extract_research_focus
)


class NLPEngine:

    def __init__(self, local_files_only=True):

        self.base_dir = Path(__file__).resolve().parent

        # Load configuration
        with open(
            self.base_dir / "configs/model_config.json",
            encoding="utf-8"
        ) as file:

            self.config = json.load(file)

        self.model_name = self.config["model_name"]
        self.max_length = self.config["max_length"]
        self.default_method = self.config["selected_method"]

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Load reference titles
        self.references = pd.read_csv(
            self.base_dir / "data/reference_titles.csv"
        )

        # Load reference embeddings
        with np.load(
            self.base_dir / "data/reference_embeddings.npz",
            allow_pickle=False
        ) as data:

            self.ref_full = data["ref_full"]
            self.ref_focus = data["ref_focus"]

            reference_ids = data["reference_ids"]

        # Validate alignment
        assert np.array_equal(
            reference_ids,
            self.references["id"].to_numpy(dtype=str)
        )

        assert self.ref_full.shape == (100, 768)
        assert self.ref_focus.shape == (100, 768)

        # Load IndoBERT
        self.tokenizer = BertTokenizer.from_pretrained(
            self.model_name,
            local_files_only=local_files_only
        )

        self.model = AutoModel.from_pretrained(
            self.model_name,
            local_files_only=local_files_only
        )

        self.model = self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def mean_pooling(last_hidden_state, attention_mask):

        mask = attention_mask.unsqueeze(-1).to(
            last_hidden_state.dtype
        )

        summed_embeddings = (
            last_hidden_state * mask
        ).sum(dim=1)

        token_counts = mask.sum(dim=1).clamp(min=1e-9)

        return summed_embeddings / token_counts

    def prepare_title(self, title):

        full_title = normalize_title(title)

        if not full_title:
            raise ValueError("Judul tidak boleh kosong.")

        research_focus = extract_research_focus(
            full_title
        )

        return {
            "full_title": full_title,
            "research_focus": research_focus
        }

    def embed_texts(self, texts):

        texts = [
            normalize_title(text)
            for text in texts
        ]

        if not texts or any(not text for text in texts):
            raise ValueError("Input teks tidak boleh kosong.")

        # Prevent silent truncation
        for text in texts:

            token_count = len(self.tokenizer.encode(
                text,
                add_special_tokens=True,
                truncation=False
            ))

            if token_count > self.max_length:
                raise ValueError(
                    f"Judul melebihi batas "
                    f"{self.max_length} token."
                )

        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        ).to(self.device)

        with torch.inference_mode():

            outputs = self.model(**encoded)

            embeddings = self.mean_pooling(
                outputs.last_hidden_state,
                encoded["attention_mask"]
            )

        return embeddings.cpu().numpy()

    def get_method_config(self, method=None):

        method = method or self.default_method

        configurations = self.config["configurations"]

        if method not in configurations:
            raise ValueError(
                f"Metode tidak dikenal: {method}"
            )

        return method, configurations[method]

    @staticmethod
    def cosine_scores(query_embedding, reference_embeddings):

        query = np.asarray(
            query_embedding,
            dtype=np.float64
        )

        references = np.asarray(
            reference_embeddings,
            dtype=np.float64
        )

        dot_products = references @ query

        query_norm = np.linalg.norm(query)

        reference_norms = np.linalg.norm(
            references,
            axis=1
        )

        if query_norm == 0 or np.any(reference_norms == 0):
            raise ValueError("Zero vector detected.")

        scores = dot_products / (
            reference_norms * query_norm
        )

        return np.clip(scores, -1.0, 1.0)

    def search_titles(self, title, method=None, top_k=10):

        method, config = self.get_method_config(method)

        alpha = config["alpha"]
        focus_weight = config["focus_weight"]
        threshold = config["threshold"]

        prepared = self.prepare_title(title)

        # Full Title Similarity
        if alpha == 1.0:

            embedding = self.embed_texts([
                prepared["full_title"]
            ])[0]

            scores = self.cosine_scores(
                embedding,
                self.ref_full
            )

        # Research Focus Similarity
        elif alpha == 0.0:

            embedding = self.embed_texts([
                prepared["research_focus"]
            ])[0]

            scores = self.cosine_scores(
                embedding,
                self.ref_focus
            )

        # Hybrid Similarity
        else:

            embeddings = self.embed_texts([
                prepared["full_title"],
                prepared["research_focus"]
            ])

            full_scores = self.cosine_scores(
                embeddings[0],
                self.ref_full
            )

            focus_scores = self.cosine_scores(
                embeddings[1],
                self.ref_focus
            )

            scores = (
                alpha * full_scores
                + focus_weight * focus_scores
            )

        results = self.references.copy()

        results["cosine_similarity"] = scores

        results["prediction"] = (
            scores >= threshold
        ).astype(int)

        results["status"] = np.where(
            results["prediction"] == 1,
            "Terindikasi Mirip",
            "Tidak Terindikasi Mirip"
        )

        # Ranking berdasarkan skor
        results = results.sort_values(
            "cosine_similarity",
            ascending=False,
            kind="stable"
        ).reset_index(drop=True)

        results.insert(
            0,
            "rank",
            np.arange(1, len(results) + 1)
        )

        similar_count = int(
            results["prediction"].sum()
        )

        highest_similarity = float(
            results.iloc[0]["cosine_similarity"]
        )

        status = (
            "Terindikasi Mirip"
            if similar_count > 0
            else "Tidak Terindikasi Mirip"
        )

        top_k = max(
            1,
            min(int(top_k), len(results))
        )

        return {
            "query": prepared["full_title"],
            "research_focus": prepared["research_focus"],
            "method": method,
            "threshold": threshold,
            "highest_similarity": highest_similarity,
            "similar_count": similar_count,
            "total_references": len(results),
            "status": status,
            "results": results.head(top_k).copy()
        }
    def compare_titles(self, title_1, title_2, method=None):

        method, config = self.get_method_config(method)

        alpha = config["alpha"]
        focus_weight = config["focus_weight"]
        threshold = config["threshold"]

        prepared_1 = self.prepare_title(title_1)
        prepared_2 = self.prepare_title(title_2)

        # Full Title Similarity
        if alpha == 1.0:

            embeddings = self.embed_texts([
                prepared_1["full_title"],
                prepared_2["full_title"]
            ])

            similarity = self.cosine_scores(
                embeddings[0],
                embeddings[1:2]
            )[0]

        # Research Focus Similarity
        elif alpha == 0.0:

            embeddings = self.embed_texts([
                prepared_1["research_focus"],
                prepared_2["research_focus"]
            ])

            similarity = self.cosine_scores(
                embeddings[0],
                embeddings[1:2]
            )[0]

        # Hybrid Similarity
        else:

            embeddings = self.embed_texts([
                prepared_1["full_title"],
                prepared_2["full_title"],
                prepared_1["research_focus"],
                prepared_2["research_focus"]
            ])

            full_score = self.cosine_scores(
                embeddings[0],
                embeddings[1:2]
            )[0]

            focus_score = self.cosine_scores(
                embeddings[2],
                embeddings[3:4]
            )[0]

            similarity = (
                alpha * full_score
                + focus_weight * focus_score
            )

        similarity = float(similarity)

        prediction = int(similarity >= threshold)

        status = (
            "Terindikasi Mirip"
            if prediction == 1
            else "Tidak Terindikasi Mirip"
        )

        return {
            "title_1": prepared_1["full_title"],
            "title_2": prepared_2["full_title"],
            "focus_1": prepared_1["research_focus"],
            "focus_2": prepared_2["research_focus"],
            "method": method,
            "similarity": similarity,
            "threshold": threshold,
            "prediction": prediction,
            "status": status
        }