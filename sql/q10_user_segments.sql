-- Full-window descriptive segments only. One row per user stays in memory.
-- The output script publishes group totals, never this user-level query.
WITH users AS (
    SELECT f.user_id,
           COUNT(*) AS unique_events,
           SUM(f.behavior_count) AS raw_events,
           SUM(CASE WHEN f.behavior_type = 4 THEN f.behavior_count ELSE 0 END)
               AS raw_purchases,
           COUNT(DISTINCT DATE(t.event_hour)) AS active_days,
           COUNT(DISTINCT CASE WHEN f.behavior_type = 4 THEN DATE(t.event_hour) END)
               AS buy_days,
           MAX(DATE(t.event_hour)) AS last_active,
           MAX(CASE WHEN f.behavior_type = 4 THEN DATE(t.event_hour) END) AS last_buy
    FROM fact_user_behavior AS f JOIN dim_time AS t ON t.time_id = f.time_id
    GROUP BY f.user_id
),
ordered AS (
    SELECT *,
           ROW_NUMBER() OVER (ORDER BY raw_events, user_id) AS pos,
           COUNT(*) OVER () AS n,
           MAX(last_active) OVER () AS end_date
    FROM users
),
cutoff AS (
    -- Include the middle two observations for even-sized samples.
    SELECT AVG(raw_events) AS median_events FROM ordered
    WHERE pos IN ((n + 1) / 2, (n + 2) / 2)
),
metrics AS (
    SELECT o.user_id, o.unique_events, o.raw_events, o.raw_purchases,
           o.active_days, o.buy_days, c.median_events,
           CAST(JULIANDAY(o.end_date) - JULIANDAY(o.last_active) AS INTEGER)
               AS inactive_days,
           CAST(JULIANDAY(o.end_date) - JULIANDAY(o.last_buy) AS INTEGER)
               AS since_buy_days
    FROM ordered AS o CROSS JOIN cutoff AS c
)
SELECT *,
       CASE
           WHEN raw_events < 20 THEN 'small_sample'
           ELSE (CASE WHEN raw_events < median_events THEN 'lower_' ELSE 'higher_' END)
             || (CASE WHEN raw_purchases = 0 THEN 'no_buy'
                      WHEN buy_days >= 2 AND 100 * raw_purchases >= 2 * raw_events
                          THEN 'high_share'
                      ELSE 'other_buy' END)
       END AS behavior_segment,
       CASE
           WHEN inactive_days >= 14 THEN 'inactive_14plus'
           WHEN inactive_days >= 7 THEN 'inactive_7_13'
           WHEN buy_days >= 5 AND since_buy_days < 7 THEN 'recent_frequent'
           ELSE 'recent_other'
       END AS activity_segment
FROM metrics
ORDER BY user_id;
