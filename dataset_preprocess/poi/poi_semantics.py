import argparse
import logging
import os
import pickle
import re
from collections import Counter
from typing import Dict, List, Optional

import numpy as np
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class POICategoryVectorizer:
    def __init__(
        self,
        yaml_file_path: str,
        vector_size: int = 300,
        min_count: int = 1,
        seed: int = 42,
    ):
        self.yaml_file_path = yaml_file_path
        self.vector_size = vector_size
        self.min_count = min_count
        self.seed = seed
        self.categories: Dict[str, List[str]] = {}
        self.keyed_vectors = None
        self.category_vectors: Dict[str, np.ndarray] = {}

    def load_poi_categories(self) -> Dict[str, List[str]]:
        if not os.path.exists(self.yaml_file_path):
            raise FileNotFoundError(f"Merge YAML file not found: {self.yaml_file_path}")
        with open(self.yaml_file_path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected mapping in YAML file: {self.yaml_file_path}")
        self.categories = {
            str(k): [str(item) for item in (v if isinstance(v, list) else [])]
            for k, v in loaded.items()
        }
        logger.info("Loaded %d POI categories from %s", len(self.categories), self.yaml_file_path)
        return self.categories

    def preprocess_text(self, text: str) -> List[str]:
        cleaned = re.sub(r"[^a-z0-9\s]", " ", str(text).lower())
        return [word for word in cleaned.split() if len(word) > 1]

    def load_pretrained_word2vec(self, model_name: str = "word2vec-google-news-300") -> None:
        import gensim.downloader as api

        logger.info("Loading pretrained Word2Vec model: %s", model_name)
        model = api.load(model_name)
        self.keyed_vectors = model.wv if hasattr(model, "wv") else model
        self.vector_size = int(self.keyed_vectors.vector_size)
        logger.info(
            "Loaded pretrained model with vocab size %d and dim %d",
            len(self.keyed_vectors.key_to_index),
            self.vector_size,
        )

    def _build_corpus(self) -> List[List[str]]:
        sentences: List[List[str]] = []
        for category, poi_list in self.categories.items():
            cat_tokens = self.preprocess_text(category)
            all_group_tokens = list(cat_tokens)
            for poi_name in poi_list:
                poi_tokens = self.preprocess_text(poi_name)
                if poi_tokens:
                    sentences.append(cat_tokens + poi_tokens)
                    sentences.append(poi_tokens)
                    all_group_tokens.extend(poi_tokens)
            if all_group_tokens:
                sentences.append(all_group_tokens)
        return sentences

    def _train_cooccurrence_fallback(
        self,
        sentences: List[List[str]],
        window: int = 5,
    ) -> Dict[str, np.ndarray]:
        token_counts = Counter(tok for sent in sentences for tok in sent)
        vocab = sorted(tok for tok, cnt in token_counts.items() if cnt >= self.min_count)
        if not vocab:
            vocab = sorted(token_counts.keys())
        word_to_idx = {w: idx for idx, w in enumerate(vocab)}
        vocab_size = len(vocab)

        cooc = np.eye(vocab_size, dtype=np.float64)
        for sent in sentences:
            indices = [word_to_idx[w] for w in sent if w in word_to_idx]
            sent_len = len(indices)
            for i, center in enumerate(indices):
                left = max(0, i - window)
                right = min(sent_len, i + window + 1)
                for j in range(left, right):
                    if i != j:
                        weight = 1.0 / float(abs(i - j))
                        cooc[center, indices[j]] += weight

        log_cooc = np.log1p(cooc)
        u_mat, s_vals, _ = np.linalg.svd(log_cooc, full_matrices=False)
        k = min(self.vector_size, u_mat.shape[1])
        base_emb = u_mat[:, :k] * np.sqrt(np.maximum(s_vals[:k], 0.0))[None, :]

        if k < self.vector_size:
            rng = np.random.default_rng(self.seed)
            proj = rng.normal(
                loc=0.0,
                scale=1.0 / np.sqrt(float(self.vector_size)),
                size=(k, self.vector_size),
            )
            full_emb = base_emb @ proj
        else:
            full_emb = base_emb

        norms = np.linalg.norm(full_emb, axis=1, keepdims=True)
        full_emb = np.where(norms > 1e-8, full_emb / (norms + 1e-8), 0.0).astype(np.float32)
        return {word: full_emb[idx] for idx, word in enumerate(vocab)}

    def train_word2vec(self, epochs: int = 50, window: int = 5) -> None:
        sentences = self._build_corpus()
        if not sentences:
            raise ValueError("No valid tokens found in category YAML to train embeddings")

        try:
            from gensim.models import Word2Vec

            model = Word2Vec(
                sentences=sentences,
                vector_size=self.vector_size,
                window=window,
                min_count=self.min_count,
                workers=1,
                sg=1,
                seed=self.seed,
                epochs=epochs,
            )
            self.keyed_vectors = model.wv
            logger.info(
                "Trained Word2Vec model with vocab size %d and dim %d",
                len(self.keyed_vectors.key_to_index),
                self.vector_size,
            )
        except ImportError:
            self.keyed_vectors = self._train_cooccurrence_fallback(sentences, window=window)
            logger.info(
                "Trained SVD co-occurrence embeddings with vocab size %d and dim %d",
                len(self.keyed_vectors),
                self.vector_size,
            )

    def get_vector(self, text: str) -> np.ndarray:
        if self.keyed_vectors is None:
            raise RuntimeError("Embeddings must be trained or loaded before vectorizing text")
        words = self.preprocess_text(text)
        vectors = [self.keyed_vectors[word] for word in words if word in self.keyed_vectors]
        if vectors:
            return np.mean(vectors, axis=0).astype(np.float32)
        return np.zeros(self.vector_size, dtype=np.float32)

    def generate_category_vectors(self, category_weight: float = 0.3) -> Dict[str, np.ndarray]:
        ordered_categories = list(self.categories.keys())
        self.category_vectors = {}
        for category in ordered_categories:
            poi_list = self.categories[category]
            category_name_vector = self.get_vector(category)
            poi_vectors = [self.get_vector(poi_name) for poi_name in poi_list]
            if poi_vectors:
                poi_avg_vector = np.mean(poi_vectors, axis=0).astype(np.float32)
                final_vector = (
                    (1.0 - category_weight) * poi_avg_vector
                    + category_weight * category_name_vector
                ).astype(np.float32)
            else:
                final_vector = category_name_vector
            self.category_vectors[category] = final_vector
        logger.info("Generated %d category vectors", len(self.category_vectors))
        return self.category_vectors

    def save_vectors(self, output_path: str) -> Dict:
        ordered_categories = [c for c in self.categories.keys() if c in self.category_vectors]
        ordered_vectors = {c: self.category_vectors[c] for c in ordered_categories}
        vector_matrix = (
            np.stack([ordered_vectors[c] for c in ordered_categories], axis=0).astype(np.float32)
            if ordered_categories
            else np.zeros((0, self.vector_size), dtype=np.float32)
        )
        save_data = {
            "category_vectors": ordered_vectors,
            "vector_matrix": vector_matrix,
            "category_order": ordered_categories,
            "vector_dim": int(vector_matrix.shape[1]) if vector_matrix.ndim == 2 else int(self.vector_size),
        }
        out_dir = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(out_dir, exist_ok=True)
        with open(output_path, "wb") as f:
            pickle.dump(save_data, f)
        logger.info(
            "Saved %d category vectors (dim=%d) to %s",
            len(ordered_categories),
            save_data["vector_dim"],
            output_path,
        )
        return save_data


def build_category_embeddings(
    merge_yaml: str,
    output_path: str,
    vector_size: int = 300,
    min_count: int = 1,
    seed: int = 42,
    category_weight: float = 0.3,
    epochs: int = 50,
    pretrained_model: Optional[str] = None,
) -> Dict:
    vectorizer = POICategoryVectorizer(
        yaml_file_path=merge_yaml,
        vector_size=vector_size,
        min_count=min_count,
        seed=seed,
    )
    vectorizer.load_poi_categories()
    if pretrained_model:
        vectorizer.load_pretrained_word2vec(pretrained_model)
    else:
        vectorizer.train_word2vec(epochs=epochs)
    vectorizer.generate_category_vectors(category_weight=category_weight)
    return vectorizer.save_vectors(output_path)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--merge-yaml", type=str, required=True)
    parser.add_argument("--output-path", type=str, required=True)
    parser.add_argument("--vector-size", type=int, default=300)
    parser.add_argument("--min-count", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--category-weight", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--pretrained-model", type=str, default=None)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    build_category_embeddings(
        merge_yaml=args.merge_yaml,
        output_path=args.output_path,
        vector_size=args.vector_size,
        min_count=args.min_count,
        seed=args.seed,
        category_weight=args.category_weight,
        epochs=args.epochs,
        pretrained_model=args.pretrained_model,
    )


if __name__ == "__main__":
    main()
