-- One row per observed category. A person may interact with many products
-- in a category but only counts once per metric for that category.
WITH category_stats AS (
    SELECT i.item_category,
           COUNT(DISTINCT f.item_id) AS distinct_items,
           COUNT(DISTINCT f.user_id) AS distinct_users,
           COUNT(DISTINCT f.user_id) FILTER (WHERE f.behavior_type = 1) AS viewers,
           COUNT(DISTINCT f.user_id) FILTER (WHERE f.behavior_type = 4) AS buyers,
           SUM(CASE WHEN f.behavior_type = 1 THEN f.behavior_count ELSE 0 END) AS raw_views,
           SUM(CASE WHEN f.behavior_type = 4 THEN f.behavior_count ELSE 0 END) AS raw_purchases
    FROM fact_user_behavior AS f
    JOIN dim_item AS i ON i.item_id = f.item_id
    GROUP BY i.item_category
)
SELECT *,
       CASE WHEN viewers > 0 THEN ROW_NUMBER() OVER (
           ORDER BY viewers DESC, raw_views DESC, item_category
       ) END AS viewer_rank,
       CASE WHEN buyers > 0 THEN ROW_NUMBER() OVER (
           ORDER BY buyers DESC, raw_purchases DESC, item_category
       ) END AS buyer_rank
FROM category_stats
ORDER BY item_category;
