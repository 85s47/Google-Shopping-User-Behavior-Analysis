-- The input is a connection-local table loaded from bounded Parquet batches.
BEGIN;
INSERT INTO dim_user SELECT DISTINCT user_id FROM stage;
INSERT INTO dim_category SELECT DISTINCT item_category FROM stage;
-- A category conflict, even across batches or users, must fail the load.
INSERT INTO dim_item (item_id, item_category)
SELECT item_id, CASE WHEN MIN(item_category) = MAX(item_category)
                     THEN MIN(item_category) ELSE NULL END
FROM stage GROUP BY item_id;

INSERT INTO dim_time (event_hour)
SELECT DISTINCT event_hour FROM stage ORDER BY event_hour;

-- Do not merge a second time. Duplicate four-field keys fail the primary key.
INSERT INTO fact_user_behavior
    (user_id, time_id, item_id, behavior_type, behavior_count)
SELECT s.user_id, t.time_id, s.item_id, s.behavior_type, s.behavior_count
FROM stage AS s JOIN dim_time AS t ON t.event_hour = s.event_hour
ORDER BY s.user_id, t.time_id, s.item_id, s.behavior_type;
DROP TABLE temp.stage;
COMMIT;

BEGIN;
CREATE INDEX idx_item_category ON dim_item(item_category);
CREATE INDEX idx_behavior_time ON fact_user_behavior(time_id, behavior_type);
CREATE INDEX idx_behavior_item ON fact_user_behavior(item_id, behavior_type);

ANALYZE;
COMMIT;
