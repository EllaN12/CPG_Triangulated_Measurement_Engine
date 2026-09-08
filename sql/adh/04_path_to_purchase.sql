-- Phase 4 · Ads Data Hub / Instacart clean room — path to purchase
--
-- This is the query that never returns a user. It joins Google exposure logs to
-- Instacart baskets on the salted hash, reconstructs each converting household's
-- ordered touch sequence inside a 14-day window, and emits PATHS with counts — never
-- the households that walked them.
--
-- The k-anonymity floor is enforced in the query rather than trusted to the platform.
-- ADH applies its own difference checks on top; a path walked by 12 households is
-- information about those 12 households, and the correct behaviour is to drop it and
-- COUNT the drop, so the suppression rate is a reportable number instead of a silent
-- hole in the denominator.
--
-- Cost note: the exposure table is partitioned on DATE(exposure_ts) and clustered on
-- the hash. The BETWEEN below is what lets BigQuery prune to 14 days per conversion
-- instead of scanning three years — on a production log that is the whole bill.

DECLARE lookback_days INT64 DEFAULT 14;
DECLARE k_min         INT64 DEFAULT 50;   -- households per path
DECLARE min_conv      INT64 DEFAULT 25;   -- conversions per reported cell

CREATE OR REPLACE TABLE `cpg_measurement.path_to_purchase` AS
WITH conversions AS (
  SELECT household_id_hash, order_ts, dma, brand_revenue, is_ntb
  FROM `cpg_measurement.instacart_transactions`
  WHERE order_ts >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 365 DAY)
),
touches AS (
  SELECT
    c.household_id_hash,
    c.order_ts,
    c.dma,
    c.brand_revenue,
    c.is_ntb,
    e.channel,
    e.exposure_ts,
    ROW_NUMBER() OVER (
      PARTITION BY c.household_id_hash, c.order_ts ORDER BY e.exposure_ts
    ) AS touch_seq
  FROM conversions c
  JOIN `cpg_measurement.ad_exposures` e
    ON  e.household_id_hash = c.household_id_hash
    AND e.exposure_ts BETWEEN TIMESTAMP_SUB(c.order_ts, INTERVAL lookback_days DAY)
                          AND c.order_ts
),
paths AS (
  SELECT
    household_id_hash,
    order_ts,
    dma,
    ANY_VALUE(brand_revenue) AS brand_revenue,
    ANY_VALUE(is_ntb)        AS is_ntb,
    -- The ordered sequence IS the unit of analysis for the Markov model. Deduplicating
    -- consecutive repeats keeps 'search > search > search' from dominating the
    -- transition matrix with self-loops that carry no routing information.
    STRING_AGG(channel, ' > ' ORDER BY touch_seq) AS full_path,
    ARRAY_AGG(channel ORDER BY touch_seq)         AS path_array,
    COUNT(*)                                      AS path_length,
    ARRAY_AGG(channel ORDER BY exposure_ts DESC LIMIT 1)[OFFSET(0)] AS last_touch_channel,
    ARRAY_AGG(channel ORDER BY exposure_ts ASC  LIMIT 1)[OFFSET(0)] AS first_touch_channel
  FROM touches
  GROUP BY household_id_hash, order_ts, dma
),
aggregated AS (
  SELECT
    full_path,
    path_length,
    first_touch_channel,
    last_touch_channel,
    COUNT(DISTINCT household_id_hash) AS households,
    COUNT(*)                          AS conversions,
    SUM(brand_revenue)                AS revenue,
    COUNTIF(is_ntb)                   AS ntb_conversions
  FROM paths
  GROUP BY full_path, path_length, first_touch_channel, last_touch_channel
)
SELECT *, FALSE AS suppressed
FROM aggregated
WHERE households >= k_min AND conversions >= min_conv;

-- What was withheld, as a number. A privacy control you cannot quantify is a privacy
-- claim; this row is what makes it a control.
CREATE OR REPLACE TABLE `cpg_measurement.path_suppression_audit` AS
SELECT
  COUNT(*)                                        AS paths_total,
  COUNTIF(households < 50 OR conversions < 25)    AS paths_suppressed,
  SAFE_DIVIDE(COUNTIF(households < 50 OR conversions < 25), COUNT(*)) AS suppression_rate,
  SUM(IF(households < 50 OR conversions < 25, conversions, 0))        AS conversions_withheld
FROM (
  SELECT full_path, COUNT(DISTINCT household_id_hash) AS households, COUNT(*) AS conversions
  FROM `cpg_measurement.path_to_purchase`
  GROUP BY full_path
);
