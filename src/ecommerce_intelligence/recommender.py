"""Гибридная рекомендательная система: товары, контент и популярность."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


class HybridRecommender:
    """Гибрид item-item CF и content-based ранжирования."""

    def __init__(
        self,
        collaborative_weight: float = 0.65,
        content_weight: float = 0.25,
        popularity_weight: float = 0.10,
    ) -> None:
        total = collaborative_weight + content_weight + popularity_weight
        if not np.isclose(total, 1.0):
            raise ValueError("Веса компонентов должны в сумме давать 1.0.")
        self.collaborative_weight = collaborative_weight
        self.content_weight = content_weight
        self.popularity_weight = popularity_weight
        self.items = pd.DataFrame()
        self.user_item = pd.DataFrame()
        self.item_similarity = np.empty((0, 0))
        self.popularity = np.empty(0)
        self.category_by_item: list[str] = []
        self.category_index: dict[str, int] = {}
        self.user_category_preferences: dict[str, np.ndarray] = {}
        self.item_positions: dict[str, int] = {}

    def fit(self, interactions: pd.DataFrame, items: pd.DataFrame) -> "HybridRecommender":
        """Обучить матрицу сходства только на переданной исторической части."""
        self.items = items.drop_duplicates("product_id").reset_index(drop=True).copy()
        item_ids = self.items["product_id"].tolist()
        matrix = interactions.pivot_table(
            index="user_id", columns="product_id", values="quantity",
            aggfunc="sum", fill_value=0,
        )
        self.user_item = matrix.reindex(columns=item_ids, fill_value=0).astype(float)
        self.item_similarity = cosine_similarity(self.user_item.T)
        item_totals = self.user_item.sum(axis=0).to_numpy(dtype=float)
        self.popularity = np.log1p(item_totals)
        if self.popularity.max() > 0:
            self.popularity = self.popularity / self.popularity.max()

        self.item_positions = {item_id: idx for idx, item_id in enumerate(item_ids)}
        categories = sorted(self.items["category"].astype(str).unique())
        self.category_index = {name: idx for idx, name in enumerate(categories)}
        self.category_by_item = self.items["category"].astype(str).tolist()

        joined = interactions.merge(
            self.items[["product_id", "category"]], on="product_id", how="left"
        )
        for user_id, group in joined.groupby("user_id"):
            counts = group["category"].value_counts()
            vector = np.zeros(len(categories), dtype=float)
            for category, count in counts.items():
                vector[self.category_index[str(category)]] = float(count)
            if vector.sum() > 0:
                vector /= vector.sum()
            self.user_category_preferences[str(user_id)] = vector
        return self

    @staticmethod
    def _scale(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        maximum = float(values.max()) if values.size else 0.0
        return values / maximum if maximum > 0 else np.zeros_like(values)

    def recommend(self, user_id: str, top_n: int = 10) -> pd.DataFrame:
        """Вернуть лучшие ещё не купленные товары; неизвестному клиенту — популярные."""
        if top_n < 1:
            raise ValueError("top_n должен быть положительным.")
        if self.items.empty:
            raise RuntimeError("Сначала вызови fit() для обучения рекомендательной системы.")

        item_ids = self.items["product_id"].tolist()
        if user_id in self.user_item.index:
            profile = self.user_item.loc[user_id].to_numpy(dtype=float)
            collaborative = profile @ self.item_similarity
            collaborative = self._scale(collaborative)
            category_preferences = self.user_category_preferences.get(
                user_id, np.zeros(len(self.category_index), dtype=float)
            )
            content = np.array([
                category_preferences[self.category_index[category]]
                for category in self.category_by_item
            ], dtype=float)
            content = self._scale(content)
            scores = (
                self.collaborative_weight * collaborative
                + self.content_weight * content
                + self.popularity_weight * self.popularity
            )
            purchased = set(
                self.user_item.columns[profile > 0].astype(str).tolist()
            )
            explanation = "Похожие товары по истории покупок и интересам"
        else:
            scores = self.popularity.copy()
            purchased = set()
            explanation = "Популярный товар: история клиента пока отсутствует"

        candidates = [
            idx for idx, product_id in enumerate(item_ids) if product_id not in purchased
        ]
        candidates.sort(key=lambda idx: scores[idx], reverse=True)
        chosen = candidates[:top_n]
        result = self.items.iloc[chosen][
            ["product_id", "product_name", "category", "price"]
        ].copy()
        result["score"] = scores[chosen]
        result["объяснение"] = explanation
        return result.reset_index(drop=True)
