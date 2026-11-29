---
doc_id: POL-MOD-001
title: Cross-Model Disagreement and Posterior Entropy Governance
effective_date: 2017-01-01
doc_type: model_governance
tags: [hmm, hamilton, gmm, disagreement, confidence_floor, entropy]
---

## Cross-Model Divergence Escalation (`HMM` vs `Hamilton` vs `GMM`)
The committee monitors three complementary latent-state specifications: the multivariate `HMM` (joint density with Markov persistence), `Hamilton` Markov-switching regression (conditional return dynamics), and the memoryless `GMM` control. Agreement across models strengthens conviction; divergence (`disagreement_detected = True`) is a formal governance trigger requiring escalation to the `frontier` reasoning tier, explicit disclosure of all `disagreement_pairs` in `data_quality_acknowledgement`, and conservative sizing bounded by the more defensive reading.

## Confidence Floor and High-Entropy Hold Rule
To prevent costly portfolio churn around regime boundaries, the `confidence_floor` is fixed at `0.55`. Whenever the primary `HMM` modal posterior `confidence < 0.55` or `normalised_entropy >= 0.55`, the signal is classified as ambiguous: the committee must default to `action = "hold_previous"` (retaining prior weights rather than trading on noisy boundary probabilities).
