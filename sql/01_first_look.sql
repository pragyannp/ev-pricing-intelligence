-- The first look: is anything missing, double, impossible or stuck? One row for each question.
SELECT 'rows' AS question, count(*) AS answer FROM panel
UNION ALL SELECT 'zones', count(DISTINCT zone) FROM panel
UNION ALL SELECT 'five-minute steps', count(DISTINCT step) FROM panel
UNION ALL SELECT 'steps missing from the clock', (max(step) - min(step) + 1) - count(DISTINCT step) FROM panel
UNION ALL SELECT 'the same zone twice at the same moment', count(*) - count(DISTINCT (step, zone)) FROM panel
UNION ALL SELECT 'empty cells', count(*) FILTER (busy IS NULL OR charging IS NULL OR kwh IS NULL OR price IS NULL) FROM panel
UNION ALL SELECT 'negative values', count(*) FILTER (busy < 0 OR charging < 0 OR kwh < 0 OR price <= 0) FROM panel
UNION ALL SELECT 'more busy piles than there are', count(*) FILTER (busy > piles) FROM panel
UNION ALL SELECT 'more piles charging than busy', count(*) FILTER (charging > busy + 0.001) FROM panel
UNION ALL SELECT 'busy, but nothing is charging', count(*) FILTER (busy > 0 AND charging = 0) FROM panel;
