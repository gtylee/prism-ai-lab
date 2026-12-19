# Prism contributor guide

- Write a hypothesis and protocol before expanding experiments.
- Test deterministic data generation, reference metrics and interventions.
- Preserve raw results and provenance; never present mock data as observations.
- Keep model-specific adapters isolated; no API secrets or proprietary inputs.
- Prefer small reproducible experiments over expensive opaque runs.
- Any claim about model internals must identify its evidence and alternative explanations.
- Run tests before proposing changes; explicitly label paths not actually exercised.
