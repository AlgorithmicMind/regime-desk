---
doc_id: POL-RISK-002
title: Market Risk Regime Allocation Limits (2019 Amendment v2)
effective_date: 2019-01-01
doc_type: risk_policy
tags: [limits, amendment, risk_off, cash_floor, var]
---

## Tightened Regime Equity Caps and Cash Liquidity Floors
Effective `2019-01-01`, this amendment supersedes the `2016` equity caps in `POL-RISK-001` during neutral and crisis states to curb tail drawdown, while maintaining the approved liquid ETF sleeve (`SPY`, `TLT`, `GLD`) plus `CASH`, long-only weights in `[0.0, 1.0]`, zero leverage, and `sum(risk_weights) <= 1.0`:
- `BULL_TREND`: maximum `SPY` weight remains `0.90`.
- `NEUTRAL_TRANSITION`: maximum `SPY` weight tightened to `0.60` (`60%`).
- `HIGH_VOL_BEAR`: maximum `SPY` weight `0.30` (`30%`), with a mandatory `CASH` liquidity floor of `0.15` (`15%`).
- `RISK_OFF`: maximum `SPY` weight tightened to `0.10` (`10%`), with a mandatory `CASH` liquidity floor of `0.50` (`50%`).

## Stress Testing and Tail Risk Reporting Requirement
Every active rebalance proposal (`action="rebalance"`) must report historical `95% VaR` (`var_95`), `95% CVaR` (`cvar_95`), and `max_drawdown` from the causal walk-forward simulator (`simulate_allocation_stress`) alongside the Sharpe delta against the regime default portfolio.
