"""Русскоязычная панель рекомендаций, сегментов и клиентской ценности."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Аналитика интернет-магазина", page_icon="🛍️", layout="wide")

st.sidebar.title("Настройки интерфейса")
theme = st.sidebar.radio("Цветовая тема", ["Светлая", "Тёмная"], horizontal=True)
if theme == "Светлая":
    background, foreground, panel, border = "#FFFFFF", "#172033", "#F4F7FB", "#DCE3EC"
else:
    background, foreground, panel, border = "#111827", "#F3F4F6", "#1F2937", "#374151"

st.markdown(
    f"""
    <style>
    .stApp, [data-testid="stAppViewContainer"] {{
        background: {background} !important; color: {foreground} !important;
    }}
    [data-testid="stSidebar"] > div:first-child {{
        background: {panel} !important; border-right: 1px solid {border};
    }}
    [data-testid="stHeader"] {{ background: {background} !important; }}
    [data-testid="stMarkdownContainer"], [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"], label, p, h1, h2, h3 {{
        color: {foreground} !important;
    }}
    [data-testid="stMetric"], [data-testid="stDataFrame"] {{
        border: 1px solid {border}; border-radius: 12px; padding: 8px;
        background: {panel};
    }}
    div[data-baseweb="select"] > div {{
        background: {panel}; color: {foreground};
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🛍️ Аналитика интернет-магазина")
st.caption("Персональные рекомендации · RFM-сегментация · прогноз ценности клиента")

model_path = Path("models/ecommerce_models.joblib")
profile_path = Path("models/customer_profiles.csv")
metadata_path = Path("models/metadata.json")
orders_path = Path("data/orders.csv")
if not all(path.exists() for path in (model_path, profile_path, metadata_path, orders_path)):
    st.warning("Модели ещё не обучены. Выполни команду обучения из README.md.")
    st.stop()

bundle = joblib.load(model_path)
profiles = pd.read_csv(profile_path)
orders = pd.read_csv(orders_path, parse_dates=["timestamp"])
metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
rec_metrics = metadata["recommendation_metrics"]
clv_metrics = metadata["clv_metrics"]

a, b, c, d = st.columns(4)
a.metric("Клиентов", f'{metadata["users"]:,}')
b.metric("Товаров", f'{metadata["items"]:,}')
c.metric("Precision@10", f'{rec_metrics["precision_at_k"]:.3f}')
d.metric("MAE прогноза CLV", f'{clv_metrics["mae"]:,.0f}')

st.subheader("Клиентский профиль")
customer_ids = profiles["user_id"].astype(str).tolist()
selected_user = st.selectbox("Выбери клиента", customer_ids)
profile = profiles.loc[profiles["user_id"].astype(str) == selected_user].iloc[0]

p1, p2, p3 = st.columns(3)
p1.metric("Сегмент", str(profile["segment"]))
p2.metric("Прогноз выручки за 90 дней", f'{profile["predicted_clv_90d"]:,.0f}')
p3.metric("Покупок в истории", f'{int(profile["orders_count"]):,}')

st.subheader("Персональные рекомендации")
recommendations = bundle["recommender"].recommend(selected_user, top_n=10)
category_translation = {
    "electronics": "Электроника",
    "home": "Товары для дома",
    "books": "Книги",
    "sports": "Спорт",
    "beauty": "Красота",
    "fashion": "Одежда и аксессуары",
}
recommendations["category"] = recommendations["category"].map(category_translation).fillna(
    recommendations["category"]
)
recommendations = recommendations.rename(columns={
    "product_id": "Код товара",
    "product_name": "Название",
    "category": "Категория",
    "price": "Цена",
    "score": "Рейтинг рекомендации",
    "объяснение": "Почему рекомендован",
})
st.dataframe(recommendations, use_container_width=True)
st.download_button(
    "Скачать рекомендации клиента",
    recommendations.to_csv(index=False).encode("utf-8"),
    file_name=f"Рекомендации_{selected_user}.csv",
    mime="text/csv",
)

st.subheader("Сегментация клиентской базы")
segment_counts = profiles["segment"].value_counts()
st.bar_chart(segment_counts)
st.dataframe(
    profiles.groupby("segment").agg(
        Клиенты=("user_id", "count"),
        Средняя_частота=("orders_count", "mean"),
        Средняя_выручка=("monetary_sum", "mean"),
        Средний_CLV=("predicted_clv_90d", "mean"),
    ).round(2),
    use_container_width=True,
)

st.subheader("Популярные категории")
category_sales = orders.groupby("product_id")["quantity"].sum().rename("покупки")
products = pd.read_csv("data/products.csv")
category_sales = category_sales.reset_index().merge(products, on="product_id")
category_sales["category"] = category_sales["category"].map(category_translation).fillna(
    category_sales["category"]
)
st.bar_chart(category_sales.groupby("category")["покупки"].sum().sort_values(ascending=False))

st.info(
    "Рекомендации и CLV построены на синтетических данных. Offline-метрики не доказывают "
    "инкрементальный эффект: для проверки коммерческой ценности нужен корректный A/B-тест."
)
