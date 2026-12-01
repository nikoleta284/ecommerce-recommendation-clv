"""Метрики качества ранжирования на отложенных покупках."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ecommerce_intelligence.recommender import HybridRecommender


def ranking_metrics(
    recommendations: list[str], relevant_items: set[str], k: int = 10
) -> dict[str, float]:
    """Посчитать Precision@K, Recall@K и NDCG@K для одного клиента."""
    if k < 1:
        raise ValueError("k должен быть положительным.")
    recommended = recommendations[:k]
    hits = [1 if item in relevant_items else 0 for item in recommended]
    precision = sum(hits) / k
    recall = sum(hits) / max(len(relevant_items), 1)
    dcg = sum(hit / np.log2(position + 2) for position, hit in enumerate(hits))
    ideal_hits = min(len(relevant_items), k)
    idcg = sum(1 / np.log2(position + 2) for position in range(ideal_hits))
    return {
        "precision_at_k": float(precision),
        "recall_at_k": float(recall),
        "ndcg_at_k": float(dcg / idcg) if idcg else 0.0,
    }


def evaluate_recommender(
    recommender: HybridRecommender, holdout: pd.DataFrame, k: int = 10
) -> dict[str, float]:
    """Оценить рекомендации по уникальным товарам, купленным после точки отсечения."""
    relevant_by_user = holdout.groupby("user_id")["product_id"].apply(
        lambda values: set(values.astype(str))
    )
    per_user = []
    for user_id, relevant in relevant_by_user.items():
        recommendations = recommender.recommend(str(user_id), top_n=k)["product_id"].tolist()
        per_user.append(ranking_metrics(recommendations, relevant, k))
    if not per_user:
        raise ValueError("В отложенном периоде не найдено покупок для оценки.")
    frame = pd.DataFrame(per_user)
    return {column: float(frame[column].mean()) for column in frame.columns} | {
        "evaluated_users": int(len(frame)),
        "k": int(k),
    }
