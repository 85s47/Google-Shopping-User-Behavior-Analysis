-- Bind ?1 to a text user ID for a local timeline or NULL for all users.
-- A row is one user in one active hour, across all products.
-- The order of names in a state is fixed by code, not by time.
WITH hourly AS (
    SELECT f.user_id, t.event_hour,
           COUNT(*) AS unique_events,
           SUM(f.behavior_count) AS raw_events,
           MAX(f.behavior_type = 1) AS viewed,
           MAX(f.behavior_type = 2) AS favorited,
           MAX(f.behavior_type = 3) AS carted,
           MAX(f.behavior_type = 4) AS bought
    FROM fact_user_behavior AS f
    JOIN dim_time AS t ON t.time_id = f.time_id
    WHERE ?1 IS NULL OR f.user_id = ?1
    GROUP BY f.user_id, f.time_id
),
states AS (
    SELECT user_id, event_hour, unique_events, raw_events, bought,
           RTRIM(
               CASE WHEN viewed THEN 'view+' ELSE '' END ||
               CASE WHEN favorited THEN 'favorite+' ELSE '' END ||
               CASE WHEN carted THEN 'cart+' ELSE '' END ||
               CASE WHEN bought THEN 'buy+' ELSE '' END, '+'
           ) AS state
    FROM hourly
),
sequence AS (
    SELECT user_id, event_hour, state, bought, unique_events, raw_events,
           ROW_NUMBER() OVER w AS step_no,
           LAG(event_hour) OVER w AS prev_hour,
           LEAD(event_hour) OVER w AS next_hour,
           LEAD(state) OVER w AS next_state
    FROM states
    WINDOW w AS (PARTITION BY user_id ORDER BY event_hour)
)
SELECT user_id, step_no, event_hour, state, bought, unique_events, raw_events,
       prev_hour, next_hour, next_state,
       (CAST(STRFTIME('%s', event_hour) AS INTEGER)
        - CAST(STRFTIME('%s', prev_hour) AS INTEGER)) / 3600 AS prev_gap_h,
       (CAST(STRFTIME('%s', next_hour) AS INTEGER)
        - CAST(STRFTIME('%s', event_hour) AS INTEGER)) / 3600 AS next_gap_h
FROM sequence
ORDER BY user_id, event_hour;
