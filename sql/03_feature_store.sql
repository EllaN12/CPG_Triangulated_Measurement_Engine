-- Phase 1 · DMA-week feature store — the single table Phases 2 and 3 read
--
-- One row per DMA-week. Media pivots to columns because that is the shape a Bayesian
-- MMM wants: geo x time x channel tensors, with controls alongside. Everything
-- downstream reads THIS, not the raw tables, so a definition change happens once.
--
-- Two modelling decisions are baked in here rather than left to the notebook:
--
--   * GQV travels with the panel. Search spend is endogenous to category demand —
--     the brand bids into interest it did not create — and query volume is the
--     instrument that lets the model separate the two. Leaving it out of the feature
--     store guarantees somebody eventually fits without it.
--   * Media enters as IMPRESSIONS with spend carried alongside, not as spend alone.
--     Meridian models response to delivery and prices it with the spend; conflating
--     the two makes a CPM change look like a media effect.

CREATE OR REPLACE TABLE `cpg_measurement.feature_store_dma_week`
PARTITION BY week_start
CLUSTER BY dma AS
WITH all_media AS (
  SELECT week_start, dma, channel, spend, impressions, clicks, unique_reach, frequency
  FROM `cpg_measurement.google_ads_media`
  UNION ALL
  SELECT week_start, dma, channel, spend, impressions, clicks, unique_reach, frequency
  FROM `cpg_measurement.instacart_rmn_media`
),
pivoted AS (
  SELECT
    week_start, dma,
    -- Impressions drive response; spend prices it. Both are needed and they are not
    -- interchangeable.
    SUM(IF(channel = 'youtube',            impressions, 0)) AS imp_youtube,
    SUM(IF(channel = 'search',             impressions, 0)) AS imp_search,
    SUM(IF(channel = 'shopping',           impressions, 0)) AS imp_shopping,
    SUM(IF(channel = 'sponsored_products', impressions, 0)) AS imp_sponsored_products,
    SUM(IF(channel = 'display_banner',     impressions, 0)) AS imp_display_banner,
    SUM(IF(channel = 'shoppable_video',    impressions, 0)) AS imp_shoppable_video,
    SUM(IF(channel = 'youtube',            spend, 0))       AS spend_youtube,
    SUM(IF(channel = 'search',             spend, 0))       AS spend_search,
    SUM(IF(channel = 'shopping',           spend, 0))       AS spend_shopping,
    SUM(IF(channel = 'sponsored_products', spend, 0))       AS spend_sponsored_products,
    SUM(IF(channel = 'display_banner',     spend, 0))       AS spend_display_banner,
    SUM(IF(channel = 'shoppable_video',    spend, 0))       AS spend_shoppable_video,
    SUM(spend)                                              AS spend_total,
    -- Reach cannot be summed across channels — the same household sees more than one.
    -- Carried per channel only, and the total is deliberately absent so nobody adds it.
    SUM(IF(channel = 'youtube', unique_reach, 0))           AS reach_youtube
  FROM all_media
  GROUP BY week_start, dma
),
conversions AS (
  SELECT
    DATE_TRUNC(DATE(order_ts), WEEK(MONDAY)) AS week_start,
    dma,
    COUNT(*)                                  AS instacart_orders,
    SUM(brand_revenue)                        AS instacart_brand_revenue,
    SUM(brand_units)                          AS instacart_brand_units,
    COUNTIF(is_ntb)                           AS ntb_customers,
    SAFE_DIVIDE(COUNTIF(is_ntb), COUNT(*))    AS ntb_rate,
    AVG(basket_size)                          AS avg_basket_size
  FROM `cpg_measurement.instacart_transactions`
  GROUP BY week_start, dma
)
SELECT
  p.week_start,
  p.dma,
  -- Outcome. POS is the modelled variable because it is omnichannel: a model fit on
  -- Instacart revenue alone would score every off-platform channel on the fraction of
  -- its effect that happened to land at one retailer.
  s.pos_sales,
  c.instacart_brand_revenue,
  c.instacart_orders,
  c.ntb_customers,
  c.ntb_rate,
  c.avg_basket_size,
  -- Controls
  s.gqv_index,
  s.acv_distribution,
  s.avg_price,
  EXTRACT(WEEK FROM p.week_start)                    AS week_of_year,
  IF(EXTRACT(MONTH FROM p.week_start) IN (11, 12), 1, 0) AS is_holiday,
  p.* EXCEPT (week_start, dma)
FROM pivoted p
JOIN `cpg_measurement.syndicated_pos` s USING (week_start, dma)
LEFT JOIN conversions c USING (week_start, dma);

-- The panel must be rectangular: Meridian's geo-hierarchical model treats a missing
-- DMA-week as a structural zero, not as missing data, and silently under-fits that
-- market. Better to fail the build.
ASSERT (
  SELECT COUNT(*) = COUNT(DISTINCT week_start) * COUNT(DISTINCT dma)
  FROM `cpg_measurement.feature_store_dma_week`
) AS 'Feature store is not rectangular — a DMA-week is missing.';
