-- Q03. Calendar weeks start on Monday, using the timestamp as recorded.
-- Find the first Monday on or after six days before the event date.
WITH hours AS MATERIALIZED (
    SELECT time_id,
           DATE(event_hour) AS day,
           DATE(event_hour, '-6 days', 'weekday 1') AS week_start
    FROM dim_time
),
weekly AS (
    SELECT h.week_start,
           MIN(h.day) AS first_day,
           MAX(h.day) AS last_day,
           COUNT(DISTINCT h.day) AS days_seen,
           COUNT(DISTINCT h.time_id) AS hours_seen,
           COUNT(DISTINCT f.user_id) AS wau,
           COUNT(DISTINCT CASE WHEN f.behavior_type = 4
                               THEN f.user_id END) AS buyers,
           COUNT(*) AS unique_events,
           SUM(f.behavior_count) AS raw_events,
           SUM(CASE WHEN f.behavior_type = 4
                    THEN f.behavior_count ELSE 0 END) AS raw_purchases
    FROM hours AS h
    JOIN fact_user_behavior AS f ON f.time_id = h.time_id
    GROUP BY h.week_start
)
SELECT week_start, first_day, last_day, days_seen, hours_seen,
       CASE WHEN hours_seen = 168 THEN 'full' ELSE 'partial' END AS coverage,
       wau, buyers, ROUND(100.0 * buyers / NULLIF(wau, 0), 4) AS buyer_pct,
       unique_events, raw_events, raw_purchases
FROM weekly
ORDER BY week_start;
