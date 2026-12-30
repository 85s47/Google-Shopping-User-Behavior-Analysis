-- Q04. Use the original log clock. Count each user once per calendar hour.
-- The second scope excludes only 2025-12-12, the Q02 peak date.
WITH slots AS MATERIALIZED (
    SELECT DATE(t.event_hour) AS event_date,
           CAST(STRFTIME('%H', t.event_hour) AS INTEGER) AS hour,
           COUNT(DISTINCT f.user_id) AS active_users,
           COUNT(DISTINCT CASE WHEN f.behavior_type = 4
                               THEN f.user_id END) AS buyers,
           COUNT(*) AS unique_events,
           SUM(f.behavior_count) AS raw_events,
           SUM(CASE WHEN f.behavior_type = 4
                    THEN f.behavior_count ELSE 0 END) AS raw_purchases
    FROM fact_user_behavior AS f
    JOIN dim_time AS t ON t.time_id = f.time_id
    GROUP BY f.time_id
),
scopes AS (
    SELECT 'all_days' AS scope, * FROM slots
    UNION ALL
    SELECT 'without_2025_12_12', * FROM slots
    WHERE event_date <> '2025-12-12'
)
SELECT scope, hour, COUNT(*) AS days_seen,
       SUM(active_users) AS active_user_hours, SUM(buyers) AS buyer_hours,
       ROUND(AVG(active_users), 2) AS avg_active,
       ROUND(AVG(buyers), 2) AS avg_buyers,
       ROUND(100.0 * SUM(buyers) / NULLIF(SUM(active_users), 0), 4) AS buyer_pct,
       SUM(unique_events) AS unique_events,
       SUM(raw_events) AS raw_events, SUM(raw_purchases) AS raw_purchases
FROM scopes
GROUP BY scope, hour
ORDER BY scope, hour;
