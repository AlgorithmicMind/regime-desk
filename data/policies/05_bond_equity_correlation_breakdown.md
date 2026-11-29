---
doc_id: POL-CORR-001
title: Bond-Equity Correlation Breakdown Policy
effective_date: 2017-06-01
doc_type: risk_policy
tags: [correlation, tlt, cash, defensive_correlation, spy_tlt_corr, 2022]
---

## Duration Hedge Failure Trigger
In standard equity sell-offs, long-duration Treasuries (`TLT`) exhibit negative correlation to equities (`SPY`) and cushion portfolio drawdowns. However, during inflationary or liquidity-liquidation shocks (2022-style regimes), stock-bond correlation turns positive and duration amplifies losses instead of hedging them.

## Mandatory TLT Cap and Cash Shift
Whenever `defensive_correlation > 0.25` or `spy_tlt_corr > 0.35` coincides with `HIGH_VOL_BEAR` or `RISK_OFF` (or `risk_off_mass >= 0.50`), Treasuries are deemed ineffective as a defensive hedge:
- Cap `TLT` allocation at `0.20` (`<= 20%`).
- Maintain `CASH` allocation at `>= 0.45` (`>= 45%`) as the primary capital-preservation reserve.
- Document the observed `defensive_correlation` and `spy_tlt_corr` values in the memo's `key_claims`.
