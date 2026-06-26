# Generation vs ABM Rank Gap Diagnostic

## Purpose

This diagnostic checks whether the KFC `lower_tier_franchise_expansion` rank gap can be closed by adding an ABM-style same-tier franchise diffusion proxy to the conditioned Monte Carlo samples.

The experiment does not overwrite the official Generation output. It is a sensitivity test for whether the rank gap is a missing-mechanism issue or a difference that should be disclosed.

## Peer Diffusion Proxy

For each generated sample, the proxy is:

`franchise_expansion_delta * lower_tier_exposure * same_tier_success_gate * brand_scale * solid_score`

It mirrors the ABM logic where lower-tier expansion is amplified by city tier, same-tier success signals, KFC's larger QSR scale, and ecosystem readiness.

## Result

- At weight 0.0, KFC lower-tier expansion rank is #5; the average absolute ABM-vs-Generation rank gap is 0.71.
- At a moderate weight 3.0, KFC lower-tier expansion improves to #3; the average absolute rank gap improves to 0.57.
- KFC lower-tier expansion reaches #2 only at weight 15.0.

This means a conservative one-shot Generation adjustment explains part of the gap, but fully forcing #2 would require a very large diffusion multiplier. The cleaner interpretation is to keep the ABM/Generation divergence visible: ABM is the dynamic emergence model; Generation is a conditioned uncertainty sampler.

## KFC Sensitivity Snapshot

| peer_diffusion_weight | scenario_id | generation_rank | abm_rank | scenario_recommendation_score | revenue_growth_lift_pp | op_margin_lift_pp | success_probability_lift_pp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | ai_store_ops | 3 | 5 | 0.472 | 0.503 | 0.21 | 1.391 |
| 0.0 | combined_bi_strategy | 1 | 1 | 0.998 | 1.47 | 0.62 | 4.389 |
| 0.0 | lower_tier_franchise_expansion | 5 | 2 | 0.359 | 0.631 | 0.057 | -0.028 |
| 0.0 | membership_personalization | 2 | 3 | 0.882 | 1.099 | 0.449 | 4.225 |
| 3.0 | ai_store_ops | 4 | 5 | 0.392 | 0.503 | 0.21 | 1.391 |
| 3.0 | combined_bi_strategy | 1 | 1 | 1.0 | 1.922 | 0.655 | 6.165 |
| 3.0 | lower_tier_franchise_expansion | 3 | 2 | 0.403 | 0.911 | 0.078 | 1.074 |
| 3.0 | membership_personalization | 2 | 3 | 0.727 | 1.099 | 0.449 | 4.225 |
| 15.0 | ai_store_ops | 5 | 5 | 0.254 | 0.503 | 0.21 | 1.391 |
| 15.0 | combined_bi_strategy | 1 | 1 | 1.0 | 3.73 | 0.792 | 13.269 |
| 15.0 | lower_tier_franchise_expansion | 2 | 2 | 0.472 | 2.033 | 0.163 | 5.481 |
| 15.0 | membership_personalization | 3 | 3 | 0.465 | 1.099 | 0.449 | 4.225 |

## Conclusion

Do not tune the official Generation ranking just to match ABM. The project should claim cross-model agreement only for the primary recommendation, `combined_bi_strategy`, and should frame KFC lower-tier expansion as an ABM-emergence option rather than a cross-model second-best recommendation.
