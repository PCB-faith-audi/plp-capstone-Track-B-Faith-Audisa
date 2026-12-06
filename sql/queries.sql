-- =====================================================================
-- sql/queries.sql  |  PesaPap capstone (Track B, Fintech and Mobile Money)
-- Database : data/pesapap_clean.db (SQLite 3.25+), built by notebooks/01_cleaning.ipynb
-- Run from : notebooks/03_analysis.ipynb
-- Conventions:
--   * Revenue and value use successful transactions only (status = 'success').
--   * Churn = no successful transaction in the last 60 days of data (2026-05-02 to 2026-06-30);
--     only churn-eligible users (signed up on or before 2026-05-01) are assessed.
--   * Privacy: any published group must have n >= 30 (HAVING clause or the publishable flag).
-- Techniques: Q1 JOIN + GROUP BY | Q2 GROUP BY + HAVING | Q3 window functions
--             Q4 CTEs + HAVING   | Q5 CTE + window function + HAVING
-- =====================================================================

-- ===== Q1 =====
-- Month-3 retention by acquisition channel
-- Question: Which channels keep users active three months after signup?
WITH eligible AS (            -- users who had time to reach month 3
    SELECT user_id, channel, signup_date
    FROM users
    WHERE signup_month <= '2026-03'
),
active_m3 AS (                -- users with a successful transaction exactly 3 calendar months after signup
    SELECT DISTINCT t.user_id
    FROM transactions t
    JOIN eligible e ON e.user_id = t.user_id
    WHERE t.status = 'success'
      AND (CAST(strftime('%Y', t.txn_date) AS INTEGER) * 12 + CAST(strftime('%m', t.txn_date) AS INTEGER))
        - (CAST(strftime('%Y', e.signup_date) AS INTEGER) * 12 + CAST(strftime('%m', e.signup_date) AS INTEGER)) = 3
)
SELECT e.channel,
       COUNT(*)                                          AS users_assessed,
       COUNT(a.user_id)                                  AS active_month3,
       ROUND(100.0 * COUNT(a.user_id) / COUNT(*), 1)     AS m3_retention_pct
FROM eligible e
LEFT JOIN active_m3 a ON a.user_id = e.user_id
GROUP BY e.channel
ORDER BY m3_retention_pct DESC;

-- ===== Q2 =====
-- Churn by acquisition channel and age band
-- Question: Which channel x age-band segments have the highest churn? (segments under 30 users suppressed)
SELECT u.channel,
       u.age_band,
       COUNT(*)                                             AS users_assessed,
       SUM(CASE WHEN a.user_id IS NULL THEN 1 ELSE 0 END)   AS churned,
       ROUND(100.0 * SUM(CASE WHEN a.user_id IS NULL THEN 1 ELSE 0 END) / COUNT(*), 1) AS churn_pct
FROM users u
LEFT JOIN (                    -- users active in the last 60 days of the data
    SELECT DISTINCT user_id
    FROM transactions
    WHERE status = 'success'
      AND txn_date >= date('2026-06-30', '-59 days')
) a ON a.user_id = u.user_id
WHERE u.churn_eligible = 1     -- signed up early enough to judge churn
GROUP BY u.channel, u.age_band
HAVING COUNT(*) >= 30          -- small-cell suppression (privacy rule, n >= 30)
ORDER BY churn_pct DESC;

-- ===== Q3 =====
-- Monthly value per active user by channel (window functions)
-- Question: Do channels differ in value per active user, and is the ranking stable month to month? (publishable = 1 only if 30+ active users)
WITH monthly AS (
    SELECT u.channel,
           t.txn_month,
           COUNT(DISTINCT t.user_id)  AS active_users,
           SUM(t.amount_kes)          AS txn_value_kes,
           SUM(t.fee_revenue_kes)     AS fee_revenue_kes
    FROM transactions t
    JOIN users u ON u.user_id = t.user_id
    WHERE t.status = 'success'
    GROUP BY u.channel, t.txn_month
)
SELECT channel,
       txn_month,
       active_users,
       CASE WHEN active_users >= 30 THEN 1 ELSE 0 END AS publishable,   -- privacy rule: n >= 30
       ROUND(txn_value_kes * 1.0 / active_users, 0)   AS value_per_active_user,
       ROUND(fee_revenue_kes * 1.0 / active_users, 1) AS fee_per_active_user,
       ROUND(SUM(fee_revenue_kes) OVER (PARTITION BY channel ORDER BY txn_month), 0) AS running_fee_revenue,
       RANK() OVER (PARTITION BY txn_month
                    ORDER BY fee_revenue_kes * 1.0 / active_users DESC)               AS rank_in_month
FROM monthly
ORDER BY txn_month, rank_in_month;

-- ===== Q4 =====
-- Churn by county vs the overall rate
-- Question: Is churn concentrated in particular counties? (counties under 30 users suppressed)
WITH user_churn AS (           -- one row per churn-eligible user
    SELECT u.user_id,
           u.county,
           CASE WHEN a.user_id IS NULL THEN 1 ELSE 0 END AS churned
    FROM users u
    LEFT JOIN (                -- users active in the last 60 days of the data
        SELECT DISTINCT user_id
        FROM transactions
        WHERE status = 'success'
          AND txn_date >= date('2026-06-30', '-59 days')
    ) a ON a.user_id = u.user_id
    WHERE u.churn_eligible = 1
),
overall AS (                   -- benchmark: churn rate across all assessed users
    SELECT 100.0 * SUM(churned) / COUNT(*) AS overall_churn_pct
    FROM user_churn
)
SELECT c.county,
       COUNT(*)                                              AS users_assessed,
       SUM(c.churned)                                        AS churned,
       ROUND(100.0 * SUM(c.churned) / COUNT(*), 1)           AS churn_pct,
       ROUND(o.overall_churn_pct, 1)                         AS overall_churn_pct,
       ROUND(100.0 * SUM(c.churned) / COUNT(*) - o.overall_churn_pct, 1) AS gap_pp
FROM user_churn c
CROSS JOIN overall o
GROUP BY c.county
HAVING COUNT(*) >= 30          -- small-cell suppression (privacy rule, n >= 30)
ORDER BY churn_pct DESC;

-- ===== Q5 =====
-- Six-month fee revenue per acquired user by channel
-- Question: Which channel delivers the most value per acquired user over six months? (users with a full 180-day window)
WITH user_value AS (           -- one row per eligible user: 180-day value, zero if never active
    SELECT u.user_id,
           u.channel,
           COALESCE(SUM(t.fee_revenue_kes), 0)                       AS fee_180d,
           COALESCE(SUM(t.amount_kes), 0)                            AS value_180d,
           COUNT(t.txn_id)                                           AS txns_180d
    FROM users u
    LEFT JOIN transactions t
           ON t.user_id = u.user_id
          AND t.status = 'success'
          AND t.txn_date BETWEEN u.signup_date AND date(u.signup_date, '+179 days')
    WHERE u.signup_date <= date('2026-06-30', '-179 days')   -- full 180-day window observed
    GROUP BY u.user_id, u.channel
),
overall AS (
    SELECT AVG(fee_180d) AS overall_avg_fee FROM user_value
)
SELECT v.channel,
       COUNT(*)                                          AS users_acquired,
       ROUND(AVG(v.fee_180d), 1)                         AS avg_fee_per_user_kes,
       ROUND(AVG(v.value_180d), 0)                       AS avg_txn_value_per_user_kes,
       ROUND(AVG(v.txns_180d), 1)                        AS avg_txns_per_user,
       ROUND(100.0 * AVG(v.fee_180d) / o.overall_avg_fee, 0) AS index_vs_overall,
       RANK() OVER (ORDER BY AVG(v.fee_180d) DESC)       AS value_rank
FROM user_value v
CROSS JOIN overall o
GROUP BY v.channel
HAVING COUNT(*) >= 30          -- privacy rule, n >= 30
ORDER BY value_rank;
