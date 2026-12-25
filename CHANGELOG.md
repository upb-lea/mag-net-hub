# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.0.12] - 2026-12-25
### Added
- Sequence-to-sequence models from the MagNet Challenge 2025 (`magnethub.sequence`), which predict a future H sequence
  from a warmup window of past B/H samples, a future B sequence and the temperature. The first set are the
  Siegen/Paderborn GRU models for 15 materials. They warn when an input is outside their training range.
- Sequence-to-sequence models `kirchgaessner2026` (classical equivalent circuit, 32 parameters per material) and
  `kirchgaessner2026_mlp16` (MLP16-scheduled equivalent circuit) for all 15 MagNet Challenge 2025 materials, a NumPy
  port of https://github.com/wkirgsn/ferrite-bh-circuit; both circuits emit an `OutOfTrainingRangeWarning`
  outside their training range.
### Fixed
- Sydney N87 normalization constants were a copy of T37's (inherited from upstream), which made the N87 model
  under-predict loss by ~48 %. They are now recomputed from the MagNet N87 training data (mean rel. error on the
  pre-test set: 48.2 % → 1.8 %). Reported in #14.
- Paderborn scale constants `MAT_CONST_H_MAX["3C95"]` and `MAT_CONST_B_MAX["T37"]` still held the training-split
  maxima, although the 2024-03-17 models were retrained on all data incl. the test split. Updated to the all-data
  maxima (median bias on the test points: 3C95 −4.1 % → −0.2 %, T37 +0.6 % → 0.0 %). Reported in #14.
- Compatibility with numpy 2.5 (`np.row_stack` was removed) and pandas 3 (read-only arrays).
- `np.trapz` replaced by `np.trapezoid` (numpy 2).
- Paderborn loss models work with torch 2.16, which removed `torch.jit.load`. Reported in #16.
### Changed
- Python 3.13 or newer is required (was 3.10). New dependencies: `jax` and `equinox`.
- Sydney accuracy unit test now uses an 8 % mean relative error threshold per material (was 47 %).
- The module `magnethub.paderborn` is now called `magnethub.paderborn_loss`. `magnethub.loss.LossModel` is unaffected.
- README documents the waveform phase convention the loss models expect.
- The Paderborn loss model files now hold plain weights (state dicts) instead of TorchScript programs, under the same
  file names; the topology is defined in `magnethub.paderborn_loss.LossPredictor`. Predictions are unchanged. Code that
  loads these files directly with `torch.jit.load` has to be adapted.

## [0.0.11] - 2024-08-27
### Fixed
- Tag bug, PiPy upload was not working

## [0.0.10] - 2024-08-04
We fixed a bug with the Sydney model, where only the last batch would be returned during batchful evaluation, instead of the full data set.

## [0.0.9] - 2024-05-24
The API was changed to accept and yield sequences of arbitrary length.
It is assumed that a provided sequence describes a full period.
Internally, the different team models work with fix sequence lengths, so the user input is 1d-interpolated linearly accordingly.

## [0.0.8] - 2024-05-23
Bump to new subversion.

## [0.0.7] - 2024-05-23
### Fixed
Small bug fixes and allow pandas >= 2 instead of >= 2.0.3, in order to avoid requirements conflict in magnet-engine

## [0.0.6] - 2024-04-30

## [0.0.5] - 2024-04-13
### Added
 - Sydney model

## [0.0.4] - 2024-03-30
### Changed
 - Change python import package name to be magnethub to avoid underscores

## [0.0.3] - 2024-03-28
### Changed
 - Change pip installation name from mag_net_hub to mag-net-hub

## [0.0.2] - 2024-03-27
### Fixed
 - Missing requirements and missing models in pip package

## [0.0.1] - 2024-03-26
### Added
 - Paderborn Model 

[unreleased]: https://github.com/upb-lea/mag-net-hub/compare/0.0.12...HEAD
[0.0.12]: https://github.com/upb-lea/mag-net-hub/compare/0.0.11...0.0.12
[0.0.11]: https://github.com/upb-lea/mag-net-hub/compare/v0.0.10...0.0.11
[0.0.10]: https://github.com/upb-lea/mag-net-hub/compare/0.0.9...v0.0.10
[0.0.9]: https://github.com/upb-lea/mag-net-hub/compare/0.0.8...0.0.9
[0.0.8]: https://github.com/upb-lea/mag-net-hub/compare/0.0.7...0.0.8
[0.0.7]: https://github.com/upb-lea/mag-net-hub/compare/0.0.6...0.0.7
[0.0.6]: https://github.com/upb-lea/mag-net-hub/compare/0.0.5...0.0.6
[0.0.5]: https://github.com/upb-lea/mag-net-hub/compare/0.0.4...0.0.5
[0.0.4]: https://github.com/upb-lea/mag-net-hub/compare/0.0.3...0.0.4
[0.0.3]: https://github.com/upb-lea/mag-net-hub/compare/0.0.2...0.0.3
[0.0.2]: https://github.com/upb-lea/mag-net-hub/compare/0.0.1...0.0.2
[0.0.1]: https://github.com/upb-lea/mag-net-hub/releases/tag/0.0.1
