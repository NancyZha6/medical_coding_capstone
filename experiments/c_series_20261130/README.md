# C-series development, validation and evaluation sources

This release follows commit `2c8f42c08fa5aa54c26e729910ab5e62c3ab03b6`.
The code inventory lists the active source files and fingerprints. Historical
results and patient data are not part of this source release.

| Phase | Source package | Entry point |
| --- | --- | --- |
| Operational development pilot | `clh_c_development_20261127_v2/` | `run_clh_c_v2_pilot_20261127.sh` |
| Full development | `clh_c_full_20261128_v3/` | `run_clh_c_full_20261128_v3.sh` |
| Separate COV8 development recovery | frozen package + adapter | `recover_clh_c_full_20261128.py` |
| Matched three-arm validation | frozen package + validation wrapper | `run_clh_c_validation_20261128.sh` |
| COV8 validation recovery | separate citation repair | `recover_clh_c_validation_20261129.py` |
| Seven-variant offline metrics | no generation | `summarize_clh_validation_all7_20261130.py` |
| Final C08 test | fresh Auditor + compact Controller | `run_clh_c08_test_20261130.sh` |

Relative entry paths in this table are rooted at the repository root. They are
kept as compatibility entry points because frozen release manifests and saved
experiment configurations pin those exact paths. Moving them would invalidate
existing source hashes. Prompts, tests and protocols are already grouped inside
their corresponding packages and experiment directories.

C08 is fixed top8. C24 uses adaptive up-to24 retrieval. COV8 is an independent
add-only discovery pass over B1 outputs. All use the fixed FY2022 reference.
See `../c08_test_20261130/README.md` for the selected final test protocol.
