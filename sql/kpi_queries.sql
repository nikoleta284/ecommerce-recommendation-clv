-- Примеры SQL для аналитической витрины интернет-магазина (PostgreSQL).
-- Таблицы: analytics.orders, analytics.customer_segments, analytics.recommendation_events.
-- Предполагаемые поля описаны в комментариях к каждому запросу.

-- 1. RFM-агрегация на выбранную дату.
-- orders: order_id, user_id, order_ts, total_amount
SELECT
    user_id,
    (DATE '2026-01-01' - MAX(order_ts::date)) AS recency_days,
    COUNT(DISTINCT order_id) AS frequency_orders,
    SUM(total_amount) AS monetary_value
FROM analytics.orders
WHERE order_ts < TIMESTAMP '2026-01-01'
GROUP BY user_id;

-- 2. Выручка, средний чек и количество заказов по сегментам.
-- customer_segments: user_id, segment_name
SELECT
    s.segment_name,
    COUNT(DISTINCT o.user_id) AS customers,
    COUNT(DISTINCT o.order_id) AS orders,
    SUM(o.total_amount) AS revenue,
    AVG(o.total_amount) AS average_order_value
FROM analytics.orders o
JOIN analytics.customer_segments s USING (user_id)
GROUP BY s.segment_name
ORDER BY revenue DESC;

-- 3. Offline-эффективность рекомендаций по сессиям.
-- recommendation_events: user_id, session_id, product_id, was_recommended,
--                        was_clicked, was_purchased
SELECT
    COUNT(*) FILTER (WHERE was_recommended) AS recommendations_shown,
    COUNT(*) FILTER (WHERE was_recommended AND was_clicked) AS clicks,
    COUNT(*) FILTER (WHERE was_recommended AND was_purchased) AS purchases,
    COUNT(*) FILTER (WHERE was_recommended AND was_clicked)::float
        / NULLIF(COUNT(*) FILTER (WHERE was_recommended), 0) AS click_through_rate,
    COUNT(*) FILTER (WHERE was_recommended AND was_purchased)::float
        / NULLIF(COUNT(*) FILTER (WHERE was_recommended), 0) AS recommendation_conversion
FROM analytics.recommendation_events;
