-- Cleaning is a list of decisions. Every rule leaves a mark first, and changes something afterwards.
CREATE OR REPLACE TABLE marked AS
WITH moves AS (
    SELECT *, busy IS DISTINCT FROM lag(busy) OVER w AS busy_moved, charging IS DISTINCT FROM lag(charging) OVER w AS charging_moved,
           (charging = 0 AND busy > 0) IS DISTINCT FROM lag(charging = 0 AND busy > 0) OVER w AS silence_moved
    FROM panel WINDOW w AS (PARTITION BY zone ORDER BY step)
), runs AS (
    SELECT *, sum(busy_moved::INT) OVER w AS busy_run, sum(charging_moved::INT) OVER w AS charging_run, sum(silence_moved::INT) OVER w AS silence_run
    FROM moves WINDOW w AS (PARTITION BY zone ORDER BY step)
)
SELECT step, moment, zone, piles, busy, charging, kwh, price,
       busy > piles AS too_many,
       charging > busy + 0.001 AS charging_above_busy,
       -- a counter that shows exactly the same number for {frozen_hours} hours is stuck, unless the zone is simply empty
       busy > 0 AND count(*) OVER (PARTITION BY zone, busy_run) >= {frozen_hours} * 12 AS stuck,
       -- cars stand there, and for {silent_hours} hours not one of them is charging: the second counter is silent
       charging = 0 AND busy > 0 AND count(*) OVER (PARTITION BY zone, silence_run) >= {silent_hours} * 12 AS silent
FROM runs;

CREATE OR REPLACE TABLE power AS
SELECT zone, median(kwh / (charging / 12)) FILTER (charging > 0) AS rated_kw FROM panel GROUP BY zone;

CREATE OR REPLACE TABLE clean AS
SELECT m.step, m.moment, m.zone, m.piles, m.price,
       least(m.charging, m.piles) AS charging,
       least(greatest(m.busy, m.charging), m.piles) AS busy,
       least(p.rated_kw, {most_kw}) AS kw,
       m.stuck OR m.silent AS unsure
FROM marked m JOIN power p USING (zone);

-- One row for each zone and hour: this is the table everything else is built from.
CREATE OR REPLACE TABLE hours AS
SELECT zone, date_trunc('hour', moment) AS hour, any_value(piles) AS piles, avg(busy) AS busy, avg(charging) AS charging,
       avg(price) AS price, any_value(kw) AS kw, avg(unsure::INT) AS unsure
FROM clean GROUP BY ALL;

-- Which zones really follow a timetable? Those whose price moves within the day on at least half of the days.
CREATE OR REPLACE TABLE timetables AS
SELECT zone, avg((swing > 0.01)::INT) >= 0.5 AS timetable
FROM (SELECT zone, moment::DATE AS day, max(price) - min(price) AS swing FROM clean GROUP BY ALL) GROUP BY zone;
