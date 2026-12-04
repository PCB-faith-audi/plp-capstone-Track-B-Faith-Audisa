"""PesaPap synthetic data generator. Seed 42 -> fully reproducible.
Run: python data/generate_pesapap.py
Outputs: data/users.csv, data/transactions.csv
Raw phone numbers are created in memory only, hashed, and discarded (never written to disk)."""
import os, hashlib
import numpy as np, pandas as pd

SEED, N_USERS = 42, 3000
START, DATA_END = pd.Timestamp("2025-01-01"), pd.Timestamp("2026-06-30")
SALT = os.environ.get("PESAPAP_SALT", "pesapap_capstone_2026")  # real data: keep secret, never commit
OUT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(SEED)

channels = ["Agent referral", "Social media", "SMS campaign", "Organic", "Employer/SACCO"]
ch_prob = [0.25, 0.25, 0.20, 0.20, 0.10]
ch_life = {"Agent referral": 8, "Social media": 3, "SMS campaign": 4, "Organic": 6, "Employer/SACCO": 10}  # mean active months
ch_rate = {"Agent referral": 6, "Social media": 4, "SMS campaign": 3, "Organic": 5, "Employer/SACCO": 8}  # txns per month
counties = ["Nairobi", "Mombasa", "Kisumu", "Nakuru", "Kirinyaga", "Eldoret (Uasin Gishu)",
            "Kiambu", "Machakos", "Meru", "Kakamega"]
age_bands = ["18-24", "25-34", "35-44", "45+"]

# ---- USERS: pseudonymise at source ----
phones = ["2547" + "".join(map(str, rng.integers(0, 10, 8))) for _ in range(N_USERS)]
user_ids = [hashlib.sha256((SALT + p).encode()).hexdigest()[:12] for p in phones]
del phones  # raw identifiers discarded

users = pd.DataFrame({
    "user_id": user_ids,
    "signup_date": START + pd.to_timedelta(rng.integers(0, 540, N_USERS), unit="D"),
    "channel": rng.choice(channels, N_USERS, p=ch_prob),
    "county": rng.choice(counties, N_USERS),
    "age_band": rng.choice(age_bands, N_USERS, p=[0.30, 0.40, 0.20, 0.10]),
})
# planted dirt: ~3% missing county, ~2% inconsistent text
users.loc[rng.choice(N_USERS, int(0.03 * N_USERS), replace=False), "county"] = np.nan
idx = rng.choice(N_USERS, int(0.02 * N_USERS), replace=False)
users.loc[idx, "county"] = users.loc[idx, "county"].map(lambda c: c.lower() + " " if isinstance(c, str) else c)

# ---- TRANSACTIONS ----
txn_types = ["send_money", "withdraw", "pay_bill", "airtime", "deposit"]
rows = []
for u in users.itertuples():
    life_days = rng.exponential(ch_life[u.channel] * 30)
    end = min(u.signup_date + pd.Timedelta(days=life_days), DATA_END)
    span = max((end - u.signup_date).days, 1)
    n = rng.poisson(ch_rate[u.channel] * span / 30)
    for off in rng.integers(0, span + 1, n):
        rows.append((u.user_id, u.signup_date + pd.Timedelta(days=int(off))))

txns = pd.DataFrame(rows, columns=["user_id", "txn_date"])
n = len(txns)
txns["txn_id"] = [f"T{i:07d}" for i in range(1, n + 1)]
txns["txn_type"] = rng.choice(txn_types, n, p=[0.30, 0.20, 0.20, 0.15, 0.15])
txns["amount_kes"] = np.round(rng.lognormal(6.5, 1.0, n), 2).clip(10, 150000)
txns["fee_kes"] = np.round(txns["amount_kes"] * 0.01, 2).clip(0, 100)
txns["status"] = rng.choice(["success", "failed"], n, p=[0.96, 0.04])
txns = txns[["txn_id", "user_id", "txn_date", "txn_type", "amount_kes", "fee_kes", "status"]]
# planted dirt: ~0.5% exact duplicate rows
txns = pd.concat([txns, txns.sample(int(0.005 * n), random_state=SEED)]).sort_values("txn_date").reset_index(drop=True)

users.to_csv(os.path.join(OUT, "users.csv"), index=False)
txns.to_csv(os.path.join(OUT, "transactions.csv"), index=False)
print(f"users: {len(users):,} | transactions: {len(txns):,} | "
      f"{txns.txn_date.min().date()} to {txns.txn_date.max().date()}")
