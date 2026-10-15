# Changes From Upstream CodeSeeker

## Provenance and Scope

- Upstream repository: https://github.com/MotzWanted/codeseeker
- Baseline commit: `d76d2c0`
- Local reproduction commit: `e616b5c` (`Add MDACE DeepSeek benchmark configuration and reproduction fixes`)
- Publication repository: https://github.com/NancyZha6/medical_coding_capstone

This project adapts CodeSeeker's Code Like Humans (CLH) pipeline for MDACE using DeepSeek-R1-Distill-Llama-70B. It is an adapted reproduction, not a model-only substitution or a claim of exact replication of the paper's configuration. The original implementation is credited to the upstream authors.

The initial publication snapshot has a separate root commit. It intentionally excludes selected data artifacts, notebooks, reports, examples, and tests; those publication exclusions should not be confused with pipeline fixes. The server repository retains the upstream history and reproduction commit.

## Changed Files

The reproduction commit records 11 changed or added files (369 insertions and 94 deletions):

| File | Purpose / known change |
| --- | --- |
| `experiments/analyse_agent.py` | Analysis-stage execution changes. A standalone 10-case limit was retained during debugging; the full benchmark calls the stage's `pipe` interface rather than that standalone entry point. Inspect the commit diff for the complete changes. |
| `experiments/benchmark.py` | Model and stage configuration used during small-run validation; not the full-dataset launch script. |
| `experiments/benchmark_mdace_full.py` | Added full-dataset benchmark entry point. Removed the debug sample limit and six manually excluded row indices for the full run. Recovery work also added a Verify checkpoint before Assign. Check the working-tree diff to confirm whether all later recovery edits are included in the committed version. |
| `src/agents/base.py` | Agent execution / error-handling changes. Inspect the commit diff for the exact implementation rather than treating this as a model configuration change. |
| `src/agents/templates/assign_agent/reasoning_v5.yml.j2` | Added an explicit instruction to return `<answer>0</answer>` when no candidate code is assignable, rather than an empty answer. |
| `src/agents/templates/verify_agent/one_per_term_v4.yml.j2` | Replaced `c.name` with `c.code` to match the candidate-code schema and avoid an undefined template value. |
| `src/dataloader/__init__.py` | Dataset-loading integration changes; see the exact diff. |
| `src/dataloader/mdace/generator.py` | Corrected headerless split CSV loading using `has_header=False`, preventing the first admission identifier in each split from being consumed as a column header. |
| `src/dataloader/mdace/prepare_mdace.py` | MDACE preprocessing compatibility changes; see the exact diff. |
| `src/dataloader/mimic_utils.py` | Shared preprocessing / identifier handling changes; see the exact diff. |
| `src/dataloader/mimiciii/prepare_mimiciii.py` | MIMIC-III preprocessing compatibility changes; see the exact diff. |

This document is based on the recorded run history and terminal commit output. It is not a substitute for reviewing the complete source diff, particularly for files whose detailed changes are not reproduced here.

## Configuration Differences

The recorded working configuration used:

- Model: `deepseek-ai/DeepSeek-R1-Distill-Llama-70B` through a local vLLM completions endpoint.
- API base: `http://127.0.0.1:6538/v1` (some configurations use the equivalent `localhost` hostname).
- Temperature: `0.0`.
- Stage token limits: Analyze 5,000; Locate 5,000; Verify 10,000; Assign 5,000.
- Analyze prompt: `analyse_agent/strict_v3`.
- Locate prompt: `locate_agent/locate_few_terms_v3`.
- Verify prompt: `verify_agent/one_per_term_v4`.
- Assign prompt: `assign_agent/reasoning_v5`.
- `all_codes=True` and response caching enabled.

The upstream configuration inspected during debugging used different prompts, temperature `0.6`, a 50,000-token setting, and `all_codes=False`. These differences matter when interpreting performance comparisons. In the inspected evaluation path, `all_codes=False` restricted retrieval using target codes; switching it is not merely a performance optimization.

## Issues and Resolutions

### Missing Admissions

The initial loader produced 556 note records covering 299 unique admissions, although the processed ICD-10-CM annotations covered 302 admissions. Headerless split CSVs had been read with the default header interpretation, losing the first admission identifier in each of the three splits. Reading them with `has_header=False` and rebuilding the dataset yielded 560 note records across 302 admissions.

Evaluation units are note records, not unique admissions. Multiple notes can belong to one admission, so 560 evaluated records do not mean 560 admissions.

### Verify Template Failure

The Verify template referenced `c.name`, but candidate objects expose fields including `code`, not `name`. Changing the reference to `c.code` aligned the template with the existing schema; the Locate output structure did not need to be redesigned for this issue.

### Assign Empty Answer Failure

A full attempt stopped during Assign after an empty answer exhausted retries. The prompt was clarified to emit the existing no-code sentinel, `<answer>0</answer>`, when no candidate is assignable. The parser already supported this sentinel. A later recovery run completed all 560 records.

### Recovery and Caching

The failed attempt did not leave a complete reusable intermediate-stage checkpoint. Recovery executed the pipeline again with response caching enabled, allowing matching cached responses to be reused. This was not a guaranteed resume from the exact failed record. A Verify checkpoint was added before Assign for future recovery.

## Recorded Completed Run

- Evaluation: 560 note records covering 302 admissions.
- Assign completed: 560 / 560.
- Process exit code: `0`.
- Overall micro F1: `0.3215558231`.
- Overall macro F1: `0.1300903857`.
- Overall precision: `0.3177816868`.
- Overall recall: `0.3254206777`.
- Contextual micro F1: `0.4491912127`.

These are recorded terminal results. The contextual metric uses a different evaluation context and should not be presented as interchangeable with overall F1. The pipeline's metric-dump behavior can overwrite a shared metrics filename with contextual results; preserve the run log when reporting both.

## Token Accounting

For the measured recovery interval, vLLM counters changed as follows:

| Counter | Before | After | Difference |
| --- | ---: | ---: | ---: |
| Prompt tokens | 50,186,022 | 54,322,196 | 4,136,174 |
| Generation tokens | 6,973,081 | 7,439,883 | 466,802 |
| Total difference | | | **4,602,976** |

This measures newly served tokens during that recovery interval, including requests that were retried. It excludes application response-cache hits and does not establish the total cost of an uncached end-to-end run or all earlier failed attempts. Attribution assumes the counters did not reset and no unrelated requests used the same server during the interval.

The measurement files were stored on the server under:

```text
/scratch/yz705/projects/CLH_reproduction/token_usage_recovery_20261009_181646/
```

## Data and Publication Boundaries

The publication snapshot retains MDACE split files and its data README. It does not include processed note-text parquet files, run logs, response caches, or checkpoints. Public availability of MDACE annotations does not automatically authorize redistribution of MIMIC clinical text injected during preprocessing. Follow the applicable dataset licenses, access agreements, and institutional requirements.

Keep upstream attribution and applicable license notices. This document does not grant a new license to upstream code or datasets.

## Reproduce the Comparison

Run these commands in the original server checkout, which retains both commits:

```bash
cd /scratch/yz705/projects/CLH_reproduction
git --no-pager diff --stat d76d2c0 e616b5c
git --no-pager diff --name-status d76d2c0 e616b5c
git --no-pager diff d76d2c0 e616b5c
```

To check for later edits not represented by the reproduction commit:

```bash
git status --short
git --no-pager diff e616b5c -- experiments src
```

Do not use the publication snapshot's file removals as evidence that those files were deleted from the working pipeline.
