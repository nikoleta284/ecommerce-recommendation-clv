"""Единый сценарий генерации данных, обучения, оценки и сохранения моделей."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from ecommerce_intelligence.customers import (
    CLV_FEATURES,
    build_customer_features,
    fit_clv_model,
    segment_customers,
)
from ecommerce_intelligence.data import generate_ecommerce_data, validate_events
from ecommerce_intelligence.evaluation import evaluate_recommender
from ecommerce_intelligence.recommender import HybridRecommender


def run_training(
    n_users: int = 500,
    n_items: int = 160,
    days: int = 365,
    seed: int = 42,
) -> dict:
    """Обучить рекомендации и CLV без использования будущих заказов в признаках."""
    root = Path.cwd()
    data_dir, model_dir, report_dir = root / "data", root / "models", root / "reports"
    for directory in (data_dir, model_dir, report_dir):
        directory.mkdir(parents=True, exist_ok=True)

    events, products, users = generate_ecommerce_data(n_users, n_items, days, seed)
    validate_events(events)
    start = pd.Timestamp(events["timestamp"].min()).normalize()
    cutoff = start + pd.Timedelta(days=days - 90)
    history = events[events["timestamp"] < cutoff].copy()
    holdout = events[events["timestamp"] >= cutoff].copy()
    if history.empty or holdout.empty:
        raise ValueError("Недостаточно заказов до или после даты отсечения.")

    recommender = HybridRecommender().fit(history, products)
    recommendation_metrics = evaluate_recommender(recommender, holdout, k=10)

    customer_features = build_customer_features(history, users, products, cutoff)
    future_spend = (
        holdout.groupby("user_id")["total_amount"]
        .sum()
        .reindex(users["user_id"], fill_value=0)
        .to_numpy(dtype=float)
    )
    target = pd.Series(future_spend, index=customer_features.index)
    clv_model, clv_metrics = fit_clv_model(customer_features, target, seed)
    segments = segment_customers(customer_features, seed)
    profiles = customer_features.merge(segments[["user_id", "segment"]], on="user_id")
    profiles["predicted_clv_90d"] = clv_model.predict(profiles[CLV_FEATURES]).clip(min=0)
    profiles["actual_future_spend_90d"] = future_spend

    metadata = {
        "recommendation_metrics": recommendation_metrics,
        "clv_metrics": clv_metrics,
        "hybrid_weights": {
            "collaborative": recommender.collaborative_weight,
            "content": recommender.content_weight,
            "popularity": recommender.popularity_weight,
        },
        "users": int(n_users),
        "items": int(n_items),
        "events": int(len(events)),
        "days": int(days),
        "cutoff": cutoff.isoformat(),
        "clv_horizon_days": 90,
        "seed": seed,
        "synthetic_data": True,
    }
    bundle = {
        "recommender": recommender,
        "clv_model": clv_model,
        "clv_features": CLV_FEATURES,
        "products": products,
        "metadata": metadata,
    }
    events.to_csv(data_dir / "orders.csv", index=False)
    products.to_csv(data_dir / "products.csv", index=False)
    users.to_csv(data_dir / "customers.csv", index=False)
    profiles.to_csv(model_dir / "customer_profiles.csv", index=False)
    joblib.dump(bundle, model_dir / "ecommerce_models.joblib", compress=3)
    (model_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (report_dir / "metrics.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение рекомендательной системы и модели CLV.")
    parser.add_argument("--users", type=int, default=500)
    parser.add_argument("--items", type=int, default=160)
    parser.add_argument("--days", type=int, default=365)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = run_training(args.users, args.items, args.days, args.seed)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
