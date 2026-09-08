-- Phase 1 · Raw landing schema (BigQuery)
--
-- Four streams from three owners. They never share a user key in the clear, which is
-- the constraint the whole architecture is built around:
--
--   google_ads_media        Google Ads      DMA-week aggregate, no user rows leave
--   instacart_rmn_media     Instacart RMN   DMA-week aggregate
--   instacart_transactions  Instacart 1P    household-level, hashed id
--   ad_exposures            Google Ads      household-level, hashed id, clean room only
--   syndicated_pos          NielsenIQ/Circana  DMA-week omnichannel ground truth
--
-- Partitioning and clustering are not decoration. `ad_exposures` is the 6M-row table
-- (billions in production); partitioning on the day and clustering on the join key is
-- what keeps a 14-day attribution lookback from scanning three years of history, and
-- it is the difference between a $0.40 query and a $40 one.

CREATE SCHEMA IF NOT EXISTS `cpg_measurement`
OPTIONS (location = 'US', description = 'Triangulated measurement engine — raw landing');

-- ---------------------------------------------------------------- off-platform media
CREATE TABLE IF NOT EXISTS `cpg_measurement.google_ads_media` (
  week_start        DATE     NOT NULL OPTIONS (description = 'Monday of the reporting week'),
  dma               STRING   NOT NULL,
  channel           STRING   NOT NULL OPTIONS (description = 'youtube | search | shopping'),
  spend             NUMERIC  NOT NULL,
  impressions       INT64    NOT NULL,
  clicks            INT64    NOT NULL,
  unique_reach      INT64    OPTIONS (description = 'Deduplicated households reached'),
  frequency         FLOAT64  OPTIONS (description = 'impressions / unique_reach')
)
PARTITION BY week_start
CLUSTER BY dma, channel
OPTIONS (description = 'Weekly Google Ads delivery by DMA. Aggregate only — no user rows.');

-- ---------------------------------------------------------------- on-platform media
CREATE TABLE IF NOT EXISTS `cpg_measurement.instacart_rmn_media` (
  week_start        DATE     NOT NULL,
  dma               STRING   NOT NULL,
  channel           STRING   NOT NULL OPTIONS (description = 'sponsored_products | display_banner | shoppable_video'),
  spend             NUMERIC  NOT NULL,
  impressions       INT64    NOT NULL,
  clicks            INT64    NOT NULL,
  unique_reach      INT64,
  frequency         FLOAT64
)
PARTITION BY week_start
CLUSTER BY dma, channel;

-- ---------------------------------------------------------------- 1P conversions
-- household_id_hash is SHA-256 over a salted, normalised email. The salt lives in
-- Secret Manager and is rotated per engagement, so a hash from one engagement cannot
-- be joined to a hash from another — a rainbow-table attack on unsalted email hashes
-- is trivial, and "it's hashed" is not by itself a privacy control.
CREATE TABLE IF NOT EXISTS `cpg_measurement.instacart_transactions` (
  order_ts          TIMESTAMP NOT NULL,
  household_id_hash BYTES     NOT NULL OPTIONS (description = 'SHA256(salt || lower(trim(email)))'),
  dma               STRING    NOT NULL,
  basket_size       NUMERIC   NOT NULL OPTIONS (description = 'Total basket value, all brands'),
  brand_revenue     NUMERIC   NOT NULL,
  brand_units       INT64     NOT NULL,
  is_ntb            BOOL      NOT NULL OPTIONS (description = 'First brand purchase, 52-week lookback'),
  sku_id            STRING
)
PARTITION BY DATE(order_ts)
CLUSTER BY household_id_hash, dma;

-- ---------------------------------------------------------------- exposure log
-- Clean-room only. This table is never SELECTed directly by the advertiser: ADH and
-- the Instacart clean room expose it through aggregate-only queries with a minimum
-- cell size. The DDL comment is the first line of that policy, not the last.
CREATE TABLE IF NOT EXISTS `cpg_measurement.ad_exposures` (
  exposure_ts       TIMESTAMP NOT NULL,
  household_id_hash BYTES     NOT NULL,
  dma               STRING    NOT NULL,
  channel           STRING    NOT NULL,
  platform          STRING    NOT NULL OPTIONS (description = 'google_ads | instacart_rmn'),
  creative_id       STRING,
  placement         STRING
)
PARTITION BY DATE(exposure_ts)
CLUSTER BY household_id_hash, channel
OPTIONS (description = 'RESTRICTED. Aggregate-only egress, k >= 50. See sql/adh/.');

-- ---------------------------------------------------------------- syndicated truth
CREATE TABLE IF NOT EXISTS `cpg_measurement.syndicated_pos` (
  week_start        DATE     NOT NULL,
  dma               STRING   NOT NULL,
  pos_sales         NUMERIC  NOT NULL OPTIONS (description = 'Omnichannel brand sales, all retailers'),
  gqv_index         FLOAT64  OPTIONS (description = 'Google Query Volume, category, indexed to 100'),
  acv_distribution  FLOAT64  OPTIONS (description = '% ACV weighted distribution'),
  avg_price         NUMERIC
)
PARTITION BY week_start
CLUSTER BY dma
OPTIONS (description = 'Stands in for NielsenIQ/Circana. Licensed data is never redistributed here.');
