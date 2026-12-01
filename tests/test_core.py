import numpy as np
import pandas as pd
import pytest

from ecommerce_intelligence.customers import (
    CLV_FEATURES,
    build_customer_features,
    segment_customers,
)
from ecommerce_intelligence.data import generate_ecommerce_data, validate_events
from ecommerce_intelligence.evaluation import ranking_metrics
from ecommerce_intelligence.recommender import HybridRecommender


def test_synthetic_shop_data_is_reproducible():
    first = generate_ecommerce_data(n_users=30, n_items=40, days=180, seed=7)
    second = generate_ecommerce_data(n_users=30, n_items=40, days=180, seed=7)
    for left, right in zip(first, second, strict=True):
        pd.testing.assert_frame_equal(left, right)
    events, products, users = first
    validate_events(events)
    assert products["product_id"].is_unique
    assert users["user_id"].is_unique
    assert (events["total_amount"] >= 0).all()


def test_generator_rejects_too_small_dimensions():
    with pytest.raises(ValueError):
        generate_ecommerce_data(n_users=5, n_items=40, days=180)


def test_hybrid_recommender_excludes_already_purchased_products():
    events, products, _ = generate_ecommerce_data(
        n_users=30, n_items=40, days=180, seed=8
    )
    model = HybridRecommender().fit(events, products)
    user_id = str(events["user_id"].iloc[0])
    bought = set(events.loc[events["user_id"] == user_id, "product_id"])
    recommended = model.recommend(user_id, top_n=10)
    assert len(recommended) <= 10
    assert bought.isdisjoint(set(recommended["product_id"]))


def test_unknown_user_gets_popular_products():
    events, products, _ = generate_ecommerce_data(
        n_users=30, n_items=40, days=180, seed=11
    )
    model = HybridRecommender().fit(events, products)
    result = model.recommend("UNKNOWN", top_n=5)
    assert len(result) == 5
    assert result["объяснение"].str.contains("Популярный товар").all()


def test_ranking_metrics_are_bounded():
    metrics = ranking_metrics(["a", "b", "c"], {"a", "c", "d"}, k=3)
    assert metrics["precision_at_k"] == pytest.approx(2 / 3)
    assert metrics["recall_at_k"] == pytest.approx(2 / 3)
    assert 0 <= metrics["ndcg_at_k"] <= 1


def test_customer_features_use_only_history_before_cutoff():
    events, products, users = generate_ecommerce_data(
        n_users=30, n_items=40, days=180, seed=14
    )
    cutoff = pd.Timestamp("2025-04-01")
    features = build_customer_features(events, users, products, cutoff)
    assert len(features) == len(users)
    assert set(CLV_FEATURES).issubset(features.columns)
    assert (features["recency_days"] >= 0).all()


def test_customer_segmentation_returns_named_groups():
    features = pd.DataFrame({
        "user_id": [f"U{i}" for i in range(30)],
        "recency_days": np.linspace(1, 200, 30),
        "orders_count": np.arange(30),
        "monetary_sum": np.linspace(50, 5000, 30),
    })
    segments = segment_customers(features)
    assert len(segments) == 30
    assert segments["segment"].notna().all()
