-- Count people over the entire observation period, not once per hour.
-- Break ties using the corresponding raw event count, then the text item ID.
WITH item_stats AS MATERIALIZED (
    SELECT item_id,
           COUNT(DISTINCT user_id) AS distinct_users,
           COUNT(DISTINCT user_id) FILTER (WHERE behavior_type = 1) AS viewers,
           COUNT(DISTINCT user_id) FILTER (WHERE behavior_type = 4) AS buyers,
           SUM(CASE WHEN behavior_type = 1 THEN behavior_count ELSE 0 END) AS raw_views,
           SUM(CASE WHEN behavior_type = 4 THEN behavior_count ELSE 0 END) AS raw_purchases
    FROM fact_user_behavior
    GROUP BY item_id
),
most_viewed AS (
    SELECT * FROM item_stats
    WHERE viewers > 0
    ORDER BY viewers DESC, raw_views DESC, item_id
    LIMIT ?1
),
most_bought AS (
    SELECT * FROM item_stats
    WHERE buyers > 0
    ORDER BY buyers DESC, raw_purchases DESC, item_id
    LIMIT ?1
),
ranked AS (
    SELECT 'viewers' AS metric,
           ROW_NUMBER() OVER (ORDER BY viewers DESC, raw_views DESC, item_id) AS position,
           *
    FROM most_viewed
    UNION ALL
    SELECT 'buyers',
           ROW_NUMBER() OVER (ORDER BY buyers DESC, raw_purchases DESC, item_id),
           *
    FROM most_bought
)
SELECT r.metric, r.position, r.item_id, i.item_category, r.distinct_users,
       r.viewers, r.buyers, r.raw_views, r.raw_purchases
FROM ranked AS r
JOIN dim_item AS i ON i.item_id = r.item_id
ORDER BY r.metric DESC, r.position;
