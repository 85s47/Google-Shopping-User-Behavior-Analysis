-- 1 view, 2 favorite, 3 cart, 4 purchase.
-- Shares use the original number of recorded actions, not hourly keys.
WITH totals AS (
    SELECT behavior_type, COUNT(*) AS unique_events,
           SUM(behavior_count) AS raw_events
    FROM fact_user_behavior
    GROUP BY behavior_type
)
SELECT behavior_type, unique_events, raw_events,
       ROUND(100.0 * raw_events / SUM(raw_events) OVER (), 4) AS raw_pct
FROM totals
ORDER BY behavior_type;
