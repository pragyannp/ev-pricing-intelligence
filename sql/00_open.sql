-- The four wide tables of the city (one column for each zone) become one long table: one row for each zone and five minutes.
CREATE OR REPLACE VIEW clock AS
SELECT row_number() OVER () AS step, make_timestamp(year, month, day, hour, minute, 0) AS moment
FROM read_csv('{raw}/time.csv');

CREATE OR REPLACE VIEW zones AS
SELECT grid AS zone, count AS piles, fast_count AS fast, slow_count AS slow, area, lon, la AS lat, CBD AS centre, dynamic_pricing AS said_timetable
FROM read_csv('{raw}/information.csv');

CREATE OR REPLACE VIEW busy AS
UNPIVOT (FROM read_csv('{raw}/occupancy.csv')) ON COLUMNS(* EXCLUDE timestamp) INTO NAME zone VALUE busy;

CREATE OR REPLACE VIEW charging AS
UNPIVOT (FROM read_csv('{raw}/duration.csv')) ON COLUMNS(* EXCLUDE timestamp) INTO NAME zone VALUE hours;

CREATE OR REPLACE VIEW energy AS
UNPIVOT (FROM read_csv('{raw}/volume.csv')) ON COLUMNS(* EXCLUDE timestamp) INTO NAME zone VALUE kwh;

CREATE OR REPLACE VIEW price AS
UNPIVOT (FROM read_csv('{raw}/price.csv')) ON COLUMNS(* EXCLUDE timestamp) INTO NAME zone VALUE price;

CREATE OR REPLACE TABLE panel AS
SELECT b.timestamp AS step, c.moment, b.zone::INT AS zone, z.piles, b.busy::DOUBLE AS busy,
       ch.hours * 12 AS charging,           -- hours of charging in five minutes, times 12 = piles that were charging
       e.kwh, p.price
FROM busy b
JOIN charging ch USING (timestamp, zone)
JOIN energy e USING (timestamp, zone)
JOIN price p USING (timestamp, zone)
JOIN clock c ON c.step = b.timestamp
JOIN zones z ON z.zone = b.zone::INT;
