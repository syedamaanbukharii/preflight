# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
this project adheres to [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-07-23

### Added
- Target-leakage detection for binary, multiclass and regression targets
  (Mann-Whitney AUC, category purity, Spearman rho).
- Structural checks: duplicate rows, near-constant features, ID-like columns,
  high cardinality, high missingness.
- Target checks: class imbalance, missing target rows, informative missingness.
- GO / REVIEW / STOP verdict with CI-friendly exit codes.
- Terminal, HTML and JSON report renderers.
- Self-registering check architecture (`@register`) for extension.
- Optional LLM summary layer (`--ai`), privacy-scoped to column names and
  aggregate statistics only.
- Optional FastAPI service (`preflight.api`).
- 43 tests including explicit false-positive regression tests.

### Fixed during development
- Category purity previously summed per-row instead of per-group, returning
  values above 1.0 and flagging every categorical column as a leak.
- Continuous float features were misclassified as ID columns because they are
  legitimately near-unique.
- ID detection threshold raised from 0.98 to 0.95 uniqueness so identifiers are
  still caught in datasets containing duplicate rows.
