"""Reusable cleaning pipeline for the PesaPap capstone.
Usage:
    from src.cleaning import clean_data
    clean_users, clean_txns, log = clean_data(raw_users, raw_txns)
Returns the clean tables plus a cleaning log (DataFrame): one row per decision."""
import numpy as np
import pandas as pd

DATA_END = pd.Timestamp("2026-06-30")
CHURN_WINDOW_DAYS = 60
VALID_COUNTIES = ["Nairobi", "Mombasa", "Kisumu", "Nakuru", "Kirinyaga",
                  "Eldoret (Uasin Gishu)", "Kiambu", "Machakos", "Meru", "Kakamega"]


def clean_data(users: pd.DataFrame, txns: pd.DataFrame, data_end: pd.Timestamp = DATA_END):
    u, t = users.copy(), txns.copy()
    log = []

    def record(step, dimension, rule, table, rows, decision, why):
        log.append({"step": step, "dimension": dimension, "rule": rule, "table": table,
                    "rows_affected": int(rows), "decision": decision, "justification": why})

    # --- types -------------------------------------------------------------
    u["signup_date"] = pd.to_datetime(u["signup_date"])
    t["txn_date"] = pd.to_datetime(t["txn_date"])

    # --- 1. Uniqueness: exact duplicate transactions -------------------------
    n_dup = t.duplicated().sum()
    t = t.drop_duplicates().reset_index(drop=True)
    record(1, "Uniqueness", "exact duplicate transaction rows", "transactions", n_dup,
           "removed (kept first)", "Identical txn_id and values; double-counts volume and revenue")
    assert t["txn_id"].is_unique, "txn_id still not unique after de-duplication"
    n_dupu = u["user_id"].duplicated().sum()
    u = u.drop_duplicates("user_id").reset_index(drop=True)
    record(2, "Uniqueness", "duplicate user_id", "users", n_dupu, "removed (kept first)",
           "user_id is the primary key")

    # --- 2. Consistency: standardise county text -------------------------------
    canon = {c.lower(): c for c in VALID_COUNTIES}
    mapped = u["county"].str.strip().str.lower().map(canon)
    n_fixed = (u["county"].notna() & (u["county"] != mapped)).sum()
    n_unmatched = (u["county"].notna() & mapped.isna()).sum()
    u["county"] = mapped
    record(3, "Consistency", "county case/whitespace variants", "users", n_fixed,
           "standardised to valid county name",
           "Same county recorded differently; splitting it would create tiny groups")
    record(4, "Validity", "county text not matching any valid county", "users", n_unmatched,
           "set to Unknown", "Cannot be mapped safely")

    # --- 3. Completeness: missing county ------------------------------------------
    n_missing = u["county"].isna().sum()
    u["county"] = u["county"].fillna("Unknown")
    record(5, "Completeness", "missing/unmatched county", "users", n_missing,
           "filled with 'Unknown', rows kept",
           "Dropping users would bias channel retention; county only matters for Q4")

    # --- 4. Consistency: orphan transactions ------------------------------------------
    n_orphan = (~t["user_id"].isin(u["user_id"])).sum()
    t = t[t["user_id"].isin(u["user_id"])].reset_index(drop=True)
    record(6, "Consistency", "orphan user_id (not in users)", "transactions", n_orphan,
           "removed", "A transaction must belong to a known user")

    # --- 5. Validity / Timeliness: impossible values and dates -----------------------------
    bad_amt = ((t["amount_kes"] < 10) | (t["amount_kes"] > 150000) | (t["fee_kes"] < 0)).sum()
    t = t[(t["amount_kes"].between(10, 150000)) & (t["fee_kes"] >= 0)].reset_index(drop=True)
    record(7, "Validity", "amount outside 10-150,000 or negative fee", "transactions", bad_amt,
           "removed", "Outside the allowed business range")
    late_t = (t["txn_date"] > data_end).sum()
    t = t[t["txn_date"] <= data_end].reset_index(drop=True)
    record(8, "Timeliness", "txn_date after data end", "transactions", late_t, "removed",
           "Outside the observation window")
    late_u = (u["signup_date"] > data_end).sum()
    u = u[u["signup_date"] <= data_end].reset_index(drop=True)
    record(9, "Timeliness", "signup_date after data end", "users", late_u, "removed",
           "Outside the observation window")
    before_signup = t.merge(u[["user_id", "signup_date"]], on="user_id")
    n_before = (before_signup["txn_date"] < before_signup["signup_date"]).sum()
    ok_ids = before_signup.loc[before_signup["txn_date"] >= before_signup["signup_date"], "txn_id"]
    t = t[t["txn_id"].isin(ok_ids)].reset_index(drop=True)
    record(10, "Accuracy", "transaction before user's signup date", "transactions", n_before,
           "removed", "Impossible sequence of events")

    # --- 6. Accuracy: fee rule and revenue --------------------------------------------------------
    exp_fee = (t["amount_kes"] * 0.01).round(2).clip(0, 100)
    n_fee = ((t["fee_kes"] - exp_fee).abs() > 0.011).sum()
    record(11, "Accuracy", "fee differs from 1% of amount (cap 100)", "transactions", n_fee,
           "none needed" if n_fee == 0 else "flagged only", "Fee rule check")
    t["is_success"] = (t["status"] == "success").astype(int)
    n_failed_fee = ((t["status"] == "failed") & (t["fee_kes"] > 0)).sum()
    t["fee_revenue_kes"] = np.where(t["is_success"] == 1, t["fee_kes"], 0.0)
    record(12, "Consistency", "failed transaction carrying a fee", "transactions", n_failed_fee,
           "rows kept; new column fee_revenue_kes = fee only if success",
           "Failed rows are needed for failure rate; failed transactions earn no revenue")

    # --- 7. Accuracy: outliers (flag only) -------------------------------------------------------------
    la = np.log1p(t["amount_kes"])
    q1, q3 = la.quantile([.25, .75])
    iqr = q3 - q1
    t["amount_outlier_flag"] = ((la < q1 - 3 * iqr) | (la > q3 + 3 * iqr)).astype(int)
    record(13, "Accuracy", "amount outliers (3xIQR, log scale)", "transactions",
           t["amount_outlier_flag"].sum(), "flagged (amount_outlier_flag), kept",
           "Large transfers are plausible; too few to distort medians")

    # --- 8. Derived fields for analysis -------------------------------------------------------------------------
    u["signup_month"] = u["signup_date"].dt.to_period("M").astype(str)
    t["txn_month"] = t["txn_date"].dt.to_period("M").astype(str)
    u["churn_eligible"] = (u["signup_date"] <= data_end - pd.Timedelta(days=CHURN_WINDOW_DAYS)).astype(int)
    record(14, "Timeliness", f"signed up within {CHURN_WINDOW_DAYS} days of data end", "users",
           (u["churn_eligible"] == 0).sum(), "kept; churn_eligible = 0",
           "Too new to judge churn; excluded from churn rates only")

    return u, t, pd.DataFrame(log)
