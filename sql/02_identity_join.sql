-- Phase 1 · Identity resolution across the wall
--
-- The advertiser has Google exposure logs. The retailer has baskets. Neither will hand
-- the other a user table, and no regulator would let them. What both CAN do is hash a
-- normalised identifier with a shared, rotating salt inside a clean room, and join on
-- the hash — the join happens, the identity does not leave.
--
-- Three failure modes this guards against, all of which have shipped in real pipelines:
--
--   1. Unsalted SHA-256 of an email is reversible by brute force. Email space is
--      small and rainbow tables for it are a commodity. The salt is what makes the
--      hash a pseudonym instead of a reversible encoding.
--   2. Inconsistent normalisation silently halves the match rate. `John@X.com ` and
--      `john@x.com` are the same person and different hashes, so normalisation is
--      pinned here, once, and both sides run this exact expression.
--   3. A join that succeeds on 8% of rows is worse than no join, because it looks
--      like a result. The match-rate assertion at the bottom fails the build instead.

-- Canonical hashing expression. Both parties run THIS, not their own version of it.
CREATE OR REPLACE FUNCTION `cpg_measurement.hash_identity`(raw STRING, salt STRING)
RETURNS BYTES
AS (
  SHA256(CONCAT(salt, LOWER(TRIM(raw))))
);

-- Resolved spine: one row per household that appears on both sides of the wall.
CREATE OR REPLACE TABLE `cpg_measurement.identity_spine`
PARTITION BY RANGE_BUCKET(dma_id, GENERATE_ARRAY(0, 30, 1))
CLUSTER BY household_id_hash AS
WITH exposed AS (
  SELECT household_id_hash, ANY_VALUE(dma) AS dma, COUNT(*) AS exposures,
         COUNT(DISTINCT channel) AS channels_touched,
         MIN(exposure_ts) AS first_exposure_ts
  FROM `cpg_measurement.ad_exposures`
  GROUP BY household_id_hash
),
purchased AS (
  SELECT household_id_hash, ANY_VALUE(dma) AS dma, COUNT(*) AS orders,
         SUM(brand_revenue) AS brand_revenue,
         LOGICAL_OR(is_ntb) AS ever_ntb,
         MIN(order_ts) AS first_order_ts
  FROM `cpg_measurement.instacart_transactions`
  GROUP BY household_id_hash
)
SELECT
  COALESCE(e.household_id_hash, p.household_id_hash) AS household_id_hash,
  COALESCE(e.dma, p.dma)                             AS dma,
  -- Deterministic surrogate for partitioning. FARM_FINGERPRINT is stable across
  -- BigQuery versions; ABS(...) % 30 keeps the bucket count aligned to the DMA count.
  MOD(ABS(FARM_FINGERPRINT(TO_HEX(COALESCE(e.household_id_hash,
                                           p.household_id_hash)))), 30) AS dma_id,
  IFNULL(e.exposures, 0)        AS exposures,
  IFNULL(e.channels_touched, 0) AS channels_touched,
  IFNULL(p.orders, 0)           AS orders,
  IFNULL(p.brand_revenue, 0)    AS brand_revenue,
  IFNULL(p.ever_ntb, FALSE)     AS ever_ntb,
  e.first_exposure_ts,
  p.first_order_ts,
  CASE
    WHEN e.household_id_hash IS NOT NULL AND p.household_id_hash IS NOT NULL THEN 'matched'
    WHEN e.household_id_hash IS NOT NULL THEN 'exposed_only'
    ELSE 'purchased_only'
  END AS match_status
FROM exposed e
FULL OUTER JOIN purchased p USING (household_id_hash);

-- Match rate is a build gate, not a dashboard tile. Below 35% the path analysis in
-- Phase 4 is describing a biased subsample and should not be run at all.
ASSERT (
  SELECT COUNTIF(match_status = 'matched') / COUNT(*)
  FROM `cpg_measurement.identity_spine`
) > 0.35 AS 'Identity match rate below 35% — check salt agreement and normalisation.';
