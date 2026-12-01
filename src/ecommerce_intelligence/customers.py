"""RFM-признаки, клиентские сегменты и прогноз CLV на 90 дней."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

CLV_FEATURES = [
    "recency_days", "customer_age_days", "orders_count", "monetary_sum",
    "avg_order_value", "units_count", "unique_products", "category_diversity",
    "discount_rate",
]


def build_customer_features(
    history: pd.DataFrame,
    users: pd.DataFrame,
    products: pd.DataFrame,
    cutoff: pd.Timestamp,
) -> pd.DataFrame:
    """Рассчитать клиентские признаки исключительно по покупкам до cutoff."""
    cutoff = pd.Timestamp(cutoff)
    past = history[history["timestamp"] < cutoff].copy()
    joined = past.merge(products[["product_id", "category"]], on="product_id", how="left")
    grouped = joined.groupby("user_id").agg(
        last_purchase=("timestamp", "max"),
        orders_count=("order_id", "nunique"),
        monetary_sum=("total_amount", "sum"),
        avg_order_value=("total_amount", "mean"),
        units_count=("quantity", "sum"),
        unique_products=("product_id", "nunique"),
        category_diversity=("category", "nunique"),
        discount_rate=("discount_pct", lambda values: float((values > 0).mean())),
    ).reset_index()
    result = users[["user_id", "signup_date"]].merge(grouped, on="user_id", how="left")
    result["recency_days"] = (
        cutoff - pd.to_datetime(result["last_purchase"])
    ).dt.total_seconds() / 86400
    result["recency_days"] = result["recency_days"].fillna(999).clip(lower=0)
    result["customer_age_days"] = (
        cutoff - pd.to_datetime(result["signup_date"])
    ).dt.total_seconds() / 86400
    result["customer_age_days"] = result["customer_age_days"].fillna(1).clip(lower=1)
    for column in [
        "orders_count", "monetary_sum", "avg_order_value", "units_count",
        "unique_products", "category_diversity", "discount_rate",
    ]:
        result[column] = result[column].fillna(0)
    return result[["user_id", *CLV_FEATURES]]


def fit_clv_model(
    features: pd.DataFrame, target: pd.Series, seed: int = 42
) -> tuple[RandomForestRegressor, dict[str, float]]:
    """Обучить регрессию ожидаемых расходов и оценить на отложенных клиентах."""
    X = features[CLV_FEATURES].astype(float)
    y = pd.Series(target, index=features.index).astype(float).clip(lower=0)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=seed
    )
    model = RandomForestRegressor(
        n_estimators=180, max_depth=10, min_samples_leaf=3,
        max_features=0.9, n_jobs=-1, random_state=seed,
    )
    model.fit(X_train, y_train)
    predictions = np.maximum(model.predict(X_test), 0)
    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
        "test_customers": int(len(y_test)),
    }
    return model, metrics


def segment_customers(features: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Сгруппировать клиентов по RFM-признакам и дать сегментам читаемые названия."""
    columns = ["recency_days", "orders_count", "monetary_sum"]
    transformed = features[columns].copy()
    transformed["orders_count"] = np.log1p(transformed["orders_count"])
    transformed["monetary_sum"] = np.log1p(transformed["monetary_sum"])
    scaled = StandardScaler().fit_transform(transformed)
    unique_rows = np.unique(scaled, axis=0)
    n_clusters = min(4, len(unique_rows))
    if n_clusters < 2:
        result = features[["user_id"]].copy()
        result["segment"] = "Недостаточно данных"
        return result
    labels = KMeans(n_clusters=n_clusters, n_init=20, random_state=seed).fit_predict(scaled)
    result = features[["user_id", *columns]].copy()
    result["cluster"] = labels
    ranking = (
        result.groupby("cluster")["monetary_sum"].mean().sort_values(ascending=False)
    )
    names = ["VIP-клиенты", "Ценные клиенты", "Перспективные", "Низкая активность"]
    segment_names = {
        int(cluster): names[min(rank, len(names) - 1)]
        for rank, cluster in enumerate(ranking.index)
    }
    result["segment"] = result["cluster"].map(segment_names)
    return result[["user_id", "cluster", "segment", *columns]]
