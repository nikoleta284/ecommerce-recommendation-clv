"""Генерация синтетических покупателей, каталога и истории заказов."""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORIES = ["electronics", "home", "books", "sports", "beauty", "fashion"]


def generate_ecommerce_data(
    n_users: int = 500,
    n_items: int = 160,
    days: int = 365,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Создать реалистичную синтетическую историю покупок с индивидуальными интересами."""
    if n_users < 20 or n_items < 30 or days < 180:
        raise ValueError("Нужно минимум 20 клиентов, 30 товаров и 180 дней истории.")

    rng = np.random.default_rng(seed)
    products = pd.DataFrame({
        "product_id": [f"P{i:05d}" for i in range(1, n_items + 1)],
        "product_name": [f"Товар {i:04d}" for i in range(1, n_items + 1)],
        "category": rng.choice(CATEGORIES, size=n_items),
        "price": np.clip(rng.lognormal(3.2, 0.65, size=n_items), 5, 2500).round(2),
        "popularity_seed": rng.lognormal(0.0, 0.7, size=n_items),
    })

    start = pd.Timestamp("2025-01-01")
    signup_offsets = rng.integers(0, min(days - 30, 250), size=n_users)
    users = pd.DataFrame({
        "user_id": [f"U{i:05d}" for i in range(1, n_users + 1)],
        "signup_date": start + pd.to_timedelta(signup_offsets, unit="D"),
        "preferred_device": rng.choice(["mobile", "desktop", "tablet"], size=n_users,
                                       p=[0.66, 0.29, 0.05]),
    })

    category_index = {category: idx for idx, category in enumerate(CATEGORIES)}
    item_indices_by_category = {
        category: np.flatnonzero(products["category"].to_numpy() == category)
        for category in CATEGORIES
    }
    item_weights = products["popularity_seed"].to_numpy(dtype=float)
    user_preferences = rng.dirichlet(np.full(len(CATEGORIES), 0.65), size=n_users)
    rows: list[dict] = []

    for user_idx, user in users.iterrows():
        purchase_count = int(rng.integers(22, 65))
        preference = user_preferences[user_idx]
        category_choices = rng.choice(len(CATEGORIES), size=purchase_count, p=preference)
        day_choices = rng.integers(int(signup_offsets[user_idx]), days, size=purchase_count)
        hour_choices = rng.integers(8, 24, size=purchase_count)

        for purchase_idx, category_num in enumerate(category_choices):
            category = CATEGORIES[int(category_num)]
            candidates = item_indices_by_category[category]
            if len(candidates) == 0:
                candidates = np.arange(n_items)
            weights = item_weights[candidates]
            weights = weights / weights.sum()
            item_idx = int(rng.choice(candidates, p=weights))
            product = products.iloc[item_idx]
            quantity = int(rng.choice([1, 1, 1, 2, 3], p=[0.58, 0.10, 0.10, 0.17, 0.05]))
            discount = float(rng.choice([0, 0, 0, 5, 10, 15], p=[0.42, 0.18, 0.12, 0.13, 0.10, 0.05]))
            unit_price = float(product["price"])
            total = quantity * unit_price * (1 - discount / 100)
            timestamp = start + pd.Timedelta(days=int(day_choices[purchase_idx]),
                                             hours=int(hour_choices[purchase_idx]))
            rows.append({
                "order_id": f"O{len(rows) + 1:08d}",
                "user_id": user["user_id"],
                "product_id": product["product_id"],
                "timestamp": timestamp,
                "quantity": quantity,
                "unit_price": unit_price,
                "discount_pct": discount,
                "total_amount": round(total, 2),
            })

    events = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    return events, products.drop(columns=["popularity_seed"]), users


def validate_events(events: pd.DataFrame) -> None:
    """Проверить структуру и базовую корректность транзакционной таблицы."""
    required = {
        "order_id", "user_id", "product_id", "timestamp",
        "quantity", "unit_price", "discount_pct", "total_amount",
    }
    missing = required.difference(events.columns)
    if missing:
        raise ValueError(f"В истории покупок отсутствуют столбцы: {sorted(missing)}")
    if events.empty:
        raise ValueError("История покупок пуста.")
    if (events["quantity"] <= 0).any() or (events["total_amount"] < 0).any():
        raise ValueError("Количество должно быть положительным, сумма — неотрицательной.")
