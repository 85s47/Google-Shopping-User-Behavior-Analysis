-- Google Shopping | SQLite 3.37+ | one row per user, hour, item and action.
-- Run against a new database. Each new connection also needs foreign_keys ON.
PRAGMA foreign_keys = ON;
BEGIN;

CREATE TABLE dim_user (
    user_id TEXT PRIMARY KEY
        CHECK (length(user_id) > 0 AND user_id NOT GLOB '*[^0-9]*')
) STRICT, WITHOUT ROWID;

CREATE TABLE dim_category (
    item_category TEXT PRIMARY KEY
        CHECK (length(item_category) > 0 AND item_category NOT GLOB '*[^0-9]*')
) STRICT, WITHOUT ROWID;

CREATE TABLE dim_item (
    item_id TEXT PRIMARY KEY
        CHECK (length(item_id) > 0 AND item_id NOT GLOB '*[^0-9]*'),
    item_category TEXT NOT NULL REFERENCES dim_category(item_category)
) STRICT, WITHOUT ROWID;

-- The timestamp uniquely identifies an observed hour. The key saves space
-- in fact_user_behavior. Use event_hour, not the surrogate key, for chronology.
CREATE TABLE dim_time (
    time_id INTEGER PRIMARY KEY,
    event_hour TEXT NOT NULL UNIQUE CHECK (
        length(event_hour) = 19
        AND event_hour GLOB '????-??-?? ??:00:00'
        AND substr(event_hour, 12, 2) BETWEEN '00' AND '23'
        AND datetime(event_hour, '+0 days') IS event_hour
    )
) STRICT;

CREATE TABLE fact_user_behavior (
    user_id TEXT NOT NULL REFERENCES dim_user(user_id),
    time_id INTEGER NOT NULL REFERENCES dim_time(time_id),
    item_id TEXT NOT NULL REFERENCES dim_item(item_id),
    behavior_type INTEGER NOT NULL CHECK (behavior_type IN (1, 2, 3, 4)),
    behavior_count INTEGER NOT NULL CHECK (behavior_count BETWEEN 1 AND 4294967295),
    PRIMARY KEY (user_id, time_id, item_id, behavior_type)
) STRICT, WITHOUT ROWID;

-- Restore the six stage-one fields. Repeated events stay in behavior_count.
CREATE VIEW v_user_behavior AS
SELECT t.event_hour AS time, b.user_id, b.item_id, i.item_category,
       b.behavior_type, b.behavior_count
FROM fact_user_behavior AS b
JOIN dim_time AS t ON t.time_id = b.time_id
JOIN dim_item AS i ON i.item_id = b.item_id;

PRAGMA user_version = 2;
COMMIT;
