---
doc_id: POL-DATA-001
title: Market Data Quality, Staleness, and Calendar Protocol
effective_date: 2016-06-01
doc_type: operational_protocol
tags: [is_stale, staleness, asof_not_in_panel, vix3m, data_quality]
---

## Stale Telemetry Handling (`is_stale = True`)
When `regimelab` reports `is_stale = True` (caused by an input outage exceeding `max_staleness = 5` trading sessions, such as missing `^VIX3M` leaving `vix_term_spread = None`), the committee must treat the regime posterior as degraded. Aggressive risk-on rebalancing is prohibited: the committee must emit either `action = "defensive_freeze"` or `action = "hold_previous"`, disclose every `stale_observation`, `missing_feature`, and `stale_input` warning in `data_quality_acknowledgement`, and forbid increasing `SPY` exposure.

## Absent As-Of Date Warning (`asof_not_in_panel`)
When the requested `asof_date` is absent from the panel (for example, a weekend or unverified exchange gap) and `regimelab` emits `asof_not_in_panel`, `is_stale = False` alone does not prove market freshness. The committee memo must explicitly cite `session_date` and `asof_not_in_panel`, and is strictly prohibited from stating that the exchange was closed for a market holiday unless verified against an official exchange calendar.
