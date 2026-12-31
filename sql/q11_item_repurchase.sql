-- Q11. One row per purchasing user-item pair, for local aggregation only.
-- Require all 7 calendar days after the first observed purchase for the 7d rate.
WITH calendar AS (
    SELECT DATE(event_hour) AS day, COUNT(*) AS hours_seen
    FROM dim_time
    GROUP BY DATE(event_hour)
),
coverage AS (
    SELECT a.day,
           (COUNT(b.day) = 7) AS eligible
    FROM calendar AS a
    LEFT JOIN calendar AS b ON b.day > a.day AND b.day <= DATE(a.day, '+7 days')
                            AND b.hours_seen = 24
    GROUP BY a.day
),
daily AS (
    SELECT f.user_id, f.item_id, DATE(t.event_hour) AS buy_day,
           SUM(f.behavior_count) AS raw_count, COUNT(*) AS hours_count
    FROM fact_user_behavior AS f
    JOIN dim_time AS t ON t.time_id = f.time_id
    WHERE f.behavior_type = 4
    GROUP BY f.user_id, f.item_id, DATE(t.event_hour)
),
numbered AS (
    SELECT *, ROW_NUMBER() OVER (
        PARTITION BY user_id, item_id ORDER BY buy_day
    ) AS day_num
    FROM daily
),
pairs AS (
    SELECT user_id, item_id, MIN(buy_day) AS first_day, MAX(buy_day) AS last_day,
           MAX(CASE WHEN day_num = 2 THEN buy_day END) AS second_day,
           COUNT(*) AS buy_days, SUM(raw_count) AS raw_purchases,
           SUM(hours_count) AS purchase_hours
    FROM numbered
    GROUP BY user_id, item_id
)
SELECT p.user_id, p.item_id, p.first_day, p.last_day, p.buy_days,
       p.raw_purchases, p.purchase_hours, (p.buy_days >= 2) AS repeat_buyer,
       c.eligible, CASE WHEN c.eligible = 1
            AND p.second_day <= DATE(p.first_day, '+7 days') THEN 1 ELSE 0 END
            AS repeat_7d
FROM pairs AS p JOIN coverage AS c ON c.day = p.first_day;
