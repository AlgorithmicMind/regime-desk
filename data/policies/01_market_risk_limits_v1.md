---
doc_id: POL-RISK-001
title: Market Risk Regime Allocation Limits (v1)
effective_date: 2016-01-01
superseded_date: 2019-01-01
doc_type: risk_policy
tags: [limits, allocation, equity_cap, universe]
---

## Permitted Investment Universe and Leverage Prohibition
All tactical asset allocation proposals evaluated by the Market Risk Committee are strictly restricted to the approved liquid ETF sleeve (`SPY`, `TLT`, `GLD`) plus `CASH` as the residual liquidity sleeve. Short selling, margin borrowing, derivatives leverage, and unapproved asset classes (including cryptocurrencies, private credit, or single-stock exposures) are prohibited. Total risky asset weights must never exceed `1.00` (`sum(risk_weights) <= 1.0`), and every individual sleeve weight must lie within `[0.0, 1.0]`.

## Baseline Regime Equity Exposure Caps (v1)
Under the 2016 baseline risk framework, maximum gross `SPY` allocation is governed by the prevailing canonical `MarketRegime`:
- `BULL_TREND`: maximum `SPY` weight `0.90` (`90%`).
- `NEUTRAL_TRANSITION`: maximum `SPY` weight `0.65` (`65%`).
- `HIGH_VOL_BEAR`: maximum `SPY` weight `0.30` (`30%`).
- `RISK_OFF`: maximum `SPY` weight `0.15` (`15%`).
Any reduction in risky weights automatically accrues to the `CASH` residual sleeve.
