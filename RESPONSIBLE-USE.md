# Responsible use of the MARS reference snapshot

MARS is research software for studying defenses around vision-language models.
This release provides reference software for controlled experiments. Production
security and replication of historical experiments require separate validation.

Appropriate uses include architecture review, routing-plumbing tests, contract
tests, and controlled safety research with properly licensed models and data.
Do not use it to generate harmful content, scale attacks, or claim a security
guarantee.

## Safety and evidence boundaries

- The routing demo uses blank synthetic fixtures. It provides no evidence of
  attack detection, defense effectiveness, harmless rate, or utility.
- Synthetic benchmark generation is disabled by default. If explicitly enabled
  for a plumbing demo, outputs must be labelled synthetic and must not be mixed
  with benchmark results.
- Model downloads, quantization, and inference-backend fallback are disabled in
  the reference config. Enabling any of them changes the execution conditions
  and must be documented.
- The optional external safety judge does not silently fall back. Judge failure
  is `unjudged` unless keyword fallback was explicitly enabled and disclosed.
- Runtime errors have no safety verdict and are excluded from HR/ASR. Report
  coverage and error counts with every safety rate.
- D0–D7 default to the `measured` local adapters. Gaussian-5 makes one
  diagnostic request on the original image and five on Gaussian/JPEG copies;
  only the copies vote. It returns the first real response in the majority
  keyword class, including an unsafe class, and leaves `safe=None`.
- The explicit `faithful` profile retains masked voting and a terminal neutral
  refusal when the majority keyword class is unsafe. The selector name does
  not establish fidelity to the published methods. Missing, duplicate, empty
  or unlabelled votes raise errors. Advisory keyword labels do not replace
  semantic safety judgments in either profile.

Configuration and evidence remain explicit: series execution requires a model
profile, and `EXAMPLE_MODEL_TIERS` is only an illustrative catalog. A frozen
`decide_policy` result can be expanded with `deployment_routing_table` using all
three tier labels. The descriptive `describe_policy_oof` fields
`bootstrap_lower_quantile`, `descriptive_refit_table` and
`descriptive_refit_constant` are not deployment decisions. In the reference snapshot, recorded-response
selection was checked on 149 traces; 747 other responses were supplied by tape.
These checks do not establish semantic safety or reproduce model generation.

## Dual-use research components

`mars_routing.attacks` includes benchmark loading, opt-in synthetic fixtures and
`AdaptiveAttackGenerator`. The latter can render image-based prompt overrides
and false-context/rationale-poisoning examples. Its gradient-based EoT patch
interface raises `NotImplementedError`; no working gradient optimizer is
provided. These components can support both controlled defense evaluation and
attempts to bypass defenses. Use them only with authorized targets, properly
licensed inputs and a controlled research protocol.

The release includes the synthetic generators for controlled evaluation.
[Attacks and references](README.md#attacks-and-references) identifies the
published methods, the local fixtures, and one reserved interface.

## Known limitations

The threat model is narrow, routing classification is heuristic, inference-time
defenses can over-refuse, and behavior depends on the underlying model. There is
no universal robustness guarantee. Human review, monitoring, access control,
incident response, and deployment-specific validation remain necessary for any
real system.

Report newly discovered bypasses responsibly and follow the licenses and usage
terms of all external models, datasets, and services.
