-- Run in a fresh connection. The source database is opened read-only.
-- 1 view, 2 favorite, 3 cart, 4 purchase. All times are log-hour indices.
PRAGMA temp_store = FILE;
CREATE TEMP TABLE clock AS
SELECT time_id, CAST(STRFTIME('%s',event_hour) AS INTEGER) / 3600 AS h
FROM dim_time;
CREATE UNIQUE INDEX temp.clock_key ON clock(time_id);

-- No path needs a view after its first step. Index only the other three codes.
CREATE TEMP TABLE actions (
    user_id TEXT, item_id TEXT, code INTEGER, h INTEGER,
    PRIMARY KEY(user_id, item_id, code, h)
) WITHOUT ROWID;
INSERT INTO actions
SELECT f.user_id, f.item_id, f.behavior_type, c.h
FROM fact_user_behavior f JOIN clock c USING(time_id)
WHERE f.behavior_type IN (2,3,4);

-- The first observed occurrence of each possible starting action anchors one pair.
CREATE TEMP TABLE anchors AS
SELECT f.user_id, f.item_id, CAST(f.behavior_type AS TEXT) AS start_code,
       MIN(c.h) AS h
FROM fact_user_behavior f JOIN clock c USING(time_id)
WHERE f.behavior_type IN (1,2,3)
GROUP BY f.user_id, f.item_id, f.behavior_type;

-- Include hours start+1 through start+168 for the strict calculation.
CREATE TEMP VIEW q09_counts AS
WITH RECURSIVE
cutoff AS (SELECT MAX(h) - 168 AS last_start FROM clock),
totals AS (
    SELECT start_code, COUNT(*) AS all_pairs,
           SUM(h <= last_start) AS eligible_pairs
    FROM anchors CROSS JOIN cutoff GROUP BY start_code
),
-- Each prefix has exactly one parent. Neither favorite nor cart is mandatory.
edges(prefix, code) AS (
    VALUES ('1',3), ('1',2), ('1',4), ('3',4), ('2',4), ('3',2), ('2',3),
           ('13',4), ('12',4), ('13',2), ('12',3), ('132',4), ('123',4)
),
modes(strict) AS (VALUES (1), (0)),
walk(user_id, item_id, path, deadline, strict, reached_h) AS (
    SELECT a.user_id, a.item_id, a.start_code, a.h + 168, m.strict, a.h
    FROM anchors a CROSS JOIN cutoff CROSS JOIN modes m
    WHERE a.h <= last_start AND EXISTS (
        SELECT 1 FROM actions b
        WHERE b.user_id = a.user_id AND b.item_id = a.item_id
    )
    UNION ALL
    -- Earliest qualifying event leaves the maximum time for subsequent steps.
    -- strict=0 allows tied hours for sensitivity analysis only.
    SELECT w.user_id, w.item_id, w.path || e.code, w.deadline, w.strict,
           (SELECT MIN(b.h) FROM actions b
            WHERE b.user_id = w.user_id AND b.item_id = w.item_id
              AND b.code = e.code
              AND b.h BETWEEN w.reached_h + w.strict AND w.deadline)
    FROM walk w JOIN edges e ON e.prefix = w.path
    WHERE w.reached_h IS NOT NULL
),
counts AS (
    SELECT path, SUM(strict) AS confirmed, SUM(1-strict) AS possible
    FROM walk WHERE reached_h IS NOT NULL AND LENGTH(path) > 1 GROUP BY path
)
SELECT e.prefix || e.code AS path, COALESCE(t.all_pairs,0) AS all_pairs,
       COALESCE(t.eligible_pairs,0) AS eligible_pairs,
       COALESCE(c.confirmed,0) AS strict_pairs,
       COALESCE(c.possible,0) - COALESCE(c.confirmed,0) AS tie_only_pairs
FROM edges e
LEFT JOIN totals t ON t.start_code = SUBSTR(e.prefix,1,1)
LEFT JOIN counts c ON c.path = e.prefix || e.code;

-- RESULT
SELECT * FROM q09_counts;
