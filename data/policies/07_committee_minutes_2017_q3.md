---
doc_id: MEMO-2017-Q3
title: Investment Committee Minutes - August 2017 Systemic Stress Review
effective_date: 2017-08-15
doc_type: committee_minutes
tags: [minutes, risk_off, absorption_delta, vix_backwardation, 2017]
---

## August 2017 Crisis Assessment and Policy Application
During the early August `2017` review (`asof_date: 2017-08-02`), `regimelab` registered `RISK_OFF` with `risk_off_mass = 1.00`, VIX term-structure backwardation (`vix_term_spread = -0.072`), and a sharp spike in systemic coupling (`absorption_delta > +1.00`). Under `POL-RISK-001`, equity exposure (`SPY`) was restricted below `0.15`.

## Correlation Breakdown Contingency
Following `POL-CORR-001`, the committee noted that any concurrent rise in `defensive_correlation` above `0.25` triggers a hard `TLT <= 0.20` cap and shifts defensive reserves into `CASH >= 0.45` (`50%` cash in the baseline `RISK_OFF` posture).
