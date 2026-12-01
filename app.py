"""Русскоязычная панель рекомендаций, сегментов и клиентской ценности."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


def apply_dashboard_style(project_name: str, icon: str) -> str:
    """Настройка темы, фирменной панели и навигации."""
    st.sidebar.markdown(
        f'<div class="brand-lockup"><div class="brand-mark">{icon}</div>'
        f'<div><div class="brand-name">DATA LAB</div>'
        f'<div class="brand-caption">{project_name}</div></div></div>',
        unsafe_allow_html=True,
    )
    theme = st.sidebar.radio(
        "Цветовая тема",
        ["Светлая", "Тёмная"],
        horizontal=True,
        key="dashboard_theme",
    )
    if theme == "Светлая":
        palette = {
            "__BG__": "#F3F6FB",
            "__FG__": "#18243A",
            "__CARD__": "#FFFFFF",
            "__SIDE__": "#EAF0F8",
            "__BORDER__": "#DFE7F1",
            "__MUTED__": "#718096",
            "__SOFT__": "#E8F0FB",
        }
    else:
        palette = {
            "__BG__": "#0B1220",
            "__FG__": "#ECF2FF",
            "__CARD__": "#121D30",
            "__SIDE__": "#0D1728",
            "__BORDER__": "#26354D",
            "__MUTED__": "#9AABC4",
            "__SOFT__": "#1A2B45",
        }
    css = """
    <style>
    :root {
      --bg: __BG__; --fg: __FG__; --card: __CARD__; --side: __SIDE__;
      --border: __BORDER__; --muted: __MUTED__; --soft: __SOFT__;
      --accent: #4F8DF7; --accent2: #78B8FF;
    }
    .stApp, [data-testid="stAppViewContainer"] { background: var(--bg); color: var(--fg); }
    [data-testid="stAppViewContainer"] .main .block-container {
      max-width: 1480px; padding-top: 1.8rem; padding-bottom: 3rem;
    }
    [data-testid="stSidebar"] { background: var(--side); border-right: 1px solid var(--border); }
    [data-testid="stSidebar"] > div:first-child { background: var(--side); }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] strong, label, .stCaption {
      color: var(--fg);
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: var(--fg); }
    [data-testid="stSidebar"] label { color: var(--muted) !important; font-weight: 600; }
    h1, h2, h3 { color: var(--fg); letter-spacing: -0.035em; }
    [data-testid="stMetric"] {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 17px; padding: 17px 19px; min-height: 112px;
      box-shadow: 0 5px 18px rgba(20, 42, 75, 0.035);
    }
    [data-testid="stMetricLabel"] p {
      color: var(--muted) !important; font-size: 0.82rem; font-weight: 650;
    }
    [data-testid="stMetricValue"] { color: var(--fg) !important; font-weight: 780; }
    [data-testid="stMetricDelta"] { font-size: 0.78rem; }
    [data-testid="stDataFrame"], [data-testid="stTable"] {
      border: 1px solid var(--border); border-radius: 14px; overflow: hidden;
    }
    [data-testid="stFileUploader"], [data-testid="stAlert"] { border-radius: 14px; }
    div[data-baseweb="select"] > div, .stTextInput input, .stTextArea textarea {
      background: var(--card); color: var(--fg); border-color: var(--border);
    }
    [data-testid="stRadio"] > div { gap: 0.35rem; }
    [data-testid="stRadio"] label {
      background: var(--card); border: 1px solid var(--border);
      padding: 0.35rem 0.65rem; border-radius: 10px;
    }
    .stButton button, .stDownloadButton button {
      border-radius: 11px; border: 1px solid #4F8DF7;
      background: #4F8DF7; color: white; font-weight: 650;
      padding: 0.55rem 1rem;
    }
    .stButton button:hover, .stDownloadButton button:hover {
      background: #3478E5; border-color: #3478E5; color: white;
    }
    .brand-lockup { display:flex; align-items:center; gap:11px; padding: 8px 2px 22px; }
    .brand-mark {
      width:42px; height:42px; display:flex; align-items:center; justify-content:center;
      border-radius:13px; background:linear-gradient(145deg,#4F8DF7,#83B9FF);
      color:#fff; font-size:21px; box-shadow:0 7px 16px rgba(79,141,247,.25);
    }
    .brand-name { color:var(--fg); font-weight:850; letter-spacing:.12em; font-size:13px; }
    .brand-caption { color:var(--muted); font-size:11px; margin-top:2px; }
    .hero {
      display:flex; align-items:center; justify-content:space-between; gap:24px;
      padding:27px 31px; border-radius:22px; margin:4px 0 25px;
      color:#fff; background:linear-gradient(115deg,#10203B 0%,#1D3D68 62%,#28558D 100%);
      box-shadow:0 13px 30px rgba(18,45,82,.16);
    }
    .hero-kicker { color:#9CC7FF; font-size:11px; font-weight:800; letter-spacing:.16em; text-transform:uppercase; }
    .hero-title { color:#fff; font-size:29px; line-height:1.16; font-weight:800; letter-spacing:-.04em; margin:8px 0 7px; }
    .hero-subtitle { color:#D5E4F8; font-size:13px; line-height:1.55; max-width:760px; }
    .hero-icon {
      min-width:68px; width:68px; height:68px; border-radius:21px;
      display:flex; align-items:center; justify-content:center; font-size:31px;
      background:rgba(255,255,255,.12); border:1px solid rgba(255,255,255,.18);
    }
    .section-heading { margin:8px 0 14px; }
    .section-kicker { color:var(--accent); font-size:10px; font-weight:850; letter-spacing:.14em; text-transform:uppercase; }
    .section-title { color:var(--fg); font-size:21px; font-weight:780; letter-spacing:-.03em; margin:4px 0 2px; }
    .section-caption { color:var(--muted); font-size:12px; }
    .soft-note {
      background:var(--soft); border:1px solid var(--border); border-radius:14px;
      padding:13px 16px; color:var(--fg); font-size:12px; line-height:1.55;
    }
    div[data-testid="stVerticalBlock"] > div:has(> div.element-container .section-heading) { gap:0; }
    @media (max-width: 800px) {
      .hero { padding:22px; }
      .hero-title { font-size:23px; }
      .hero-icon { min-width:54px; width:54px; height:54px; }
    }
    </style>
    """
    for token, value in palette.items():
        css = css.replace(token, value)
    st.markdown(css, unsafe_allow_html=True)
    st.sidebar.markdown("---")
    st.sidebar.caption("ПОРТФОЛИО · DATA SCIENCE")
    return theme


def render_hero(kicker: str, title: str, subtitle: str, icon: str) -> None:
    st.markdown(
        f'<div class="hero"><div><div class="hero-kicker">{kicker}</div>'
        f'<div class="hero-title">{title}</div><div class="hero-subtitle">{subtitle}</div>'
        f'</div><div class="hero-icon">{icon}</div></div>',
        unsafe_allow_html=True,
    )


def section_heading(title: str, caption: str, kicker: str = "АНАЛИТИКА") -> None:
    st.markdown(
        f'<div class="section-heading"><div class="section-kicker">{kicker}</div>'
        f'<div class="section-title">{title}</div><div class="section-caption">{caption}</div></div>',
        unsafe_allow_html=True,
    )


def render_metrics(items: list[tuple[str, str, str | None]]) -> None:
    columns = st.columns(len(items))
    for column, (label, value, delta) in zip(columns, items):
        with column:
            st.metric(label, value, delta)

st.set_page_config(page_title="Аналитика интернет-магазина", page_icon="🛍️", layout="wide")
apply_dashboard_style("Commerce Intelligence", "🛍️")
render_hero(
    "COMMERCE  /  CUSTOMER VALUE",
    "Аналитика интернет-магазина",
    "Персональные рекомендации, RFM-сегментация и прогноз ценности клиента на 90 дней",
    "🛍️",
)

# Автоматическая подготовка демонстрационных артефактов при первом запуске в облаке.
_required_artifacts = ["models/ecommerce_models.joblib","models/customer_profiles.csv","models/metadata.json","data/orders.csv","data/products.csv"]
if not all(Path(path).exists() for path in _required_artifacts):
    try:
        with st.spinner("Создаём историю покупок, сегменты и рекомендательную модель…"):
            from ecommerce_intelligence.train import run_training
            run_training(n_users=300, n_items=100, days=365, seed=42)
    except Exception as error:
        st.error("Не удалось автоматически подготовить демонстрационную модель.")
        st.exception(error)
        st.stop()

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
category_translation = {
    "electronics": "Электроника",
    "home": "Товары для дома",
    "books": "Книги",
    "sports": "Спорт",
    "beauty": "Красота",
    "fashion": "Одежда и аксессуары",
}
section = st.sidebar.radio(
    "РАЗДЕЛ",
    ["Обзор", "Клиенты и рекомендации", "Сегменты"],
    label_visibility="collapsed",
)
customer_ids = profiles["user_id"].astype(str).tolist()
selected_user = st.sidebar.selectbox("Клиент для анализа", customer_ids)
profile = profiles.loc[profiles["user_id"].astype(str) == selected_user].iloc[0]
recommendations = bundle["recommender"].recommend(selected_user, top_n=10)
recommendations["category"] = recommendations["category"].map(
    category_translation
).fillna(recommendations["category"])
recommendations = recommendations.rename(columns={
    "product_id": "Код товара",
    "product_name": "Название",
    "category": "Категория",
    "price": "Цена",
    "score": "Рейтинг рекомендации",
    "объяснение": "Почему рекомендован",
})
segment_counts = profiles["segment"].value_counts()
segment_summary = profiles.groupby("segment").agg(
    Клиенты=("user_id", "count"),
    Средняя_частота=("orders_count", "mean"),
    Средняя_выручка=("monetary_sum", "mean"),
    Средний_CLV=("predicted_clv_90d", "mean"),
).round(2)
products = pd.read_csv("data/products.csv")
category_sales = orders.groupby("product_id")["quantity"].sum().rename("покупки")
category_sales = category_sales.reset_index().merge(products, on="product_id")
category_sales["category"] = category_sales["category"].map(
    category_translation
).fillna(category_sales["category"])
popular_categories = category_sales.groupby("category")["покупки"].sum().sort_values(
    ascending=False
)

if section == "Обзор":
    section_heading("Сводка бизнеса", "Размер каталога, качество рекомендаций и прогноз клиентской ценности")
    render_metrics([
        ("Клиентов", f'{metadata["users"]:,}', None),
        ("Товаров", f'{metadata["items"]:,}', None),
        ("Precision@10", f'{rec_metrics["precision_at_k"]:.3f}', None),
        ("MAE прогноза CLV", f'{clv_metrics["mae"]:,.0f}', None),
    ])
    st.markdown("")
    left, right = st.columns(2, gap="large")
    with left:
        section_heading("Сегменты клиентов", "Размер каждой группы в клиентской базе", "RFM АНАЛИТИКА")
        st.bar_chart(segment_counts)
    with right:
        section_heading("Популярные категории", "Суммарное количество проданных единиц", "ТОВАРНАЯ АНАЛИТИКА")
        st.bar_chart(popular_categories)
    st.markdown(
        f'<div class="soft-note">Сейчас выбран клиент <b>{selected_user}</b>. '
        f'Прогноз CLV на 90 дней: <b>{profile["predicted_clv_90d"]:,.0f}</b>. '
        f'Открой раздел «Клиенты и рекомендации», чтобы посмотреть персональную выдачу.</div>',
        unsafe_allow_html=True,
    )

elif section == "Клиенты и рекомендации":
    section_heading("Профиль клиента", "Покупательская активность и индивидуальный прогноз ценности")
    render_metrics([
        ("RFM-сегмент", str(profile["segment"]), None),
        ("Прогноз CLV · 90 дней", f'{profile["predicted_clv_90d"]:,.0f}', None),
        ("Покупок в истории", f'{int(profile["orders_count"]):,}', None),
    ])
    section_heading("Персональные рекомендации", "Топ-10 позиций гибридной рекомендательной системы", "RECOMMENDER")
    st.dataframe(recommendations, use_container_width=True, hide_index=True)
    st.download_button(
        "Скачать рекомендации клиента",
        recommendations.to_csv(index=False).encode("utf-8"),
        file_name=f"Рекомендации_{selected_user}.csv",
        mime="text/csv",
    )
    st.info(
        "Рекомендации построены на исторических взаимодействиях и свойствах товаров. "
        "Их коммерческий эффект следует проверять A/B-тестом."
    )

else:
    section_heading("Сегментация клиентской базы", "Сравнение частоты покупок, выручки и прогнозного CLV")
    render_metrics([
        ("Количество сегментов", str(len(segment_counts)), None),
        ("Клиентов в базе", f"{len(profiles):,}", None),
        ("Средний CLV · 90 дней", f'{profiles["predicted_clv_90d"].mean():,.0f}', None),
    ])
    left, right = st.columns(2, gap="large")
    with left:
        section_heading("Размер сегментов", "Число клиентов по каждой группе", "RFM")
        st.bar_chart(segment_counts)
    with right:
        section_heading("CLV по сегментам", "Средний прогноз ценности на 90 дней", "CUSTOMER VALUE")
        st.bar_chart(segment_summary["Средний_CLV"])
    st.dataframe(
        segment_summary.rename(columns={
            "Клиенты": "Количество клиентов",
            "Средняя_частота": "Среднее число покупок",
            "Средняя_выручка": "Средняя выручка",
            "Средний_CLV": "Средний CLV · 90 дней",
        }),
        use_container_width=True,
    )
    section_heading("Популярность категорий", "Продажи в разрезе товарных категорий", "КАТЕГОРИИ")
    st.bar_chart(popular_categories)

st.markdown(
    '<div class="soft-note">Данные в проекте синтетические. Offline-метрики не доказывают '
    'инкрементальный эффект рекомендаций или точность долгосрочного CLV в реальном бизнесе. '
    'Для оценки коммерческой ценности необходим корректный A/B-тест.</div>',
    unsafe_allow_html=True,
)
