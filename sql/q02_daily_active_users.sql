-- Q02. A user with any recorded action is active once per calendar day.
-- All dates follow the source timestamps. Multiple purchases still count as one buyer.
WITH daily AS (
    SELECT DATE(t.event_hour) AS event_date,
           COUNT(DISTINCT f.user_id) AS dau,
           COUNT(DISTINCT CASE WHEN f.behavior_type = 4
                               THEN f.user_id END) AS buyers,
           COUNT(*) AS unique_events,
           SUM(f.behavior_count) AS raw_events,
           SUM(CASE WHEN f.behavior_type = 4
                    THEN f.behavior_count ELSE 0 END) AS raw_purchases
    FROM fact_user_behavior AS f
    JOIN dim_time AS t ON t.time_id = f.time_id
    GROUP BY DATE(t.event_hour)
)
SELECT event_date, dau, buyers,
       ROUND(100.0 * buyers / NULLIF(dau, 0), 4) AS buyer_pct,
       unique_events, raw_events, raw_purchases
FROM daily
ORDER BY event_date;
