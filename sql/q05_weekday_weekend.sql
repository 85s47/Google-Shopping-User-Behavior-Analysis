-- Use the source calendar. Weekdays here mean Mon-Fri, without holiday adjustments.
-- Each user counts at most once per date for activity and once for buying.
WITH daily AS MATERIALIZED (
    SELECT DATE(t.event_hour) AS event_date,
           COUNT(DISTINCT t.time_id) AS hours_seen,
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
),
scopes AS (
    SELECT 'all_days' AS scope, * FROM daily
    UNION ALL
    SELECT 'without_2025_12_12', * FROM daily
    WHERE event_date <> '2025-12-12'
      AND EXISTS (SELECT 1 FROM daily WHERE event_date = '2025-12-12')
),
classified AS (
    SELECT *, CASE WHEN STRFTIME('%w', event_date) IN ('0', '6')
                   THEN 'weekend' ELSE 'weekday' END AS day_type
    FROM scopes
)
SELECT scope, day_type, COUNT(*) AS days_seen,
       SUM(hours_seen) AS hours_seen,
       ROUND(AVG(dau), 2) AS avg_dau,
       ROUND(AVG(buyers), 2) AS avg_buyers,
       ROUND(100.0 * SUM(buyers) / NULLIF(SUM(dau), 0), 4) AS buyer_pct,
       ROUND(AVG(raw_events), 2) AS avg_events,
       ROUND(AVG(raw_purchases), 2) AS avg_purchases,
       ROUND(1.0 * SUM(raw_events) / NULLIF(SUM(dau), 0), 2) AS events_per_active_day,
       SUM(dau) AS active_user_days, SUM(buyers) AS buyer_days,
       SUM(unique_events) AS unique_events, SUM(raw_events) AS raw_events,
       SUM(raw_purchases) AS raw_purchases
FROM classified
GROUP BY scope, day_type
ORDER BY scope, day_type;
