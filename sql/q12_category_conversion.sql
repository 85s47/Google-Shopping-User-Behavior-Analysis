-- Within each user-category pair the first view fixes a single 168-hour window.
-- Only the timestamp determines event order. Equal-hour matches are ambiguous.
WITH bounds AS (
    SELECT DATETIME(MAX(event_hour), '-168 hours') AS cutoff
    FROM dim_time
),
events AS (
    SELECT f.user_id, i.item_category, f.behavior_type, f.behavior_count,
           t.event_hour,
           MIN(CASE WHEN f.behavior_type = 1 THEN t.event_hour END)
              OVER (PARTITION BY f.user_id, i.item_category) AS first_view
    FROM fact_user_behavior AS f
    JOIN dim_item AS i ON i.item_id = f.item_id
    JOIN dim_time AS t ON t.time_id = f.time_id
),
pairs AS (
    SELECT user_id, item_category, first_view,
           SUM(CASE WHEN behavior_type = 1 THEN behavior_count ELSE 0 END) AS views,
           SUM(CASE WHEN behavior_type = 4 THEN behavior_count ELSE 0 END) AS buys,
           MAX(CASE WHEN behavior_type = 4 AND event_hour > first_view
                    AND event_hour <= DATETIME(first_view, '+168 hours')
                    THEN 1 ELSE 0 END) AS later,
           MAX(CASE WHEN behavior_type = 4 AND event_hour = first_view
                    THEN 1 ELSE 0 END) AS tied
    FROM events
    GROUP BY user_id, item_category, first_view
)
SELECT item_category, COUNT(*) AS distinct_users, SUM(views) AS raw_views,
       SUM(buys) AS raw_purchases, SUM(buys > 0) AS buyers,
       COUNT(first_view) AS viewers,
       COUNT(*) FILTER (WHERE first_view <= cutoff) AS eligible,
       COUNT(*) FILTER (WHERE first_view <= cutoff AND later = 1) AS strict,
       COUNT(*) FILTER (WHERE first_view <= cutoff AND later = 0 AND tied = 1)
         AS tie_only
FROM pairs CROSS JOIN bounds
GROUP BY item_category
ORDER BY item_category;
