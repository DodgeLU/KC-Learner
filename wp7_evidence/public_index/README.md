# Public aggregate evidence index

SoftwareX major revision, SOFTX-D-26-01417. This directory holds the
sanitized, manuscript-facing aggregate evidence for the KC-Learner CPU
baseline. All paths are repository-relative. The values are copied from the
accepted evidence; the authoritative originals stay in the local
`wp5_evidence/`, `wp6_evidence/` and `wp7_evidence/` trees, which are not
published.

Nothing here contains learner identifiers, vocabulary token lists, raw
records or labels, per-interaction predictions, checkpoint contents, or
absolute machine paths.

## Public versus retained-local

- Publicly accessible in this repository: this index and the five summary
  JSON files next to it.
- Retained locally only (not published): the authoritative original
  evidence trees (`wp4_evidence/` outside this repository, and
  `wp5_evidence/`, `wp6_evidence/`, `wp7_evidence/` inside it), checkpoints,
  prediction traces, venvs and run outputs. Each summary records its source
  files so a reader can see where a value came from without the originals
  being distributed.

## Files

| File | Content | Source (accepted evidence) |
|---|---|---|
| `wp4_summary.json` | AKT on Algebra I 2005-2006 (WP4): TRAIN/VALID configuration, checkpoint-selection rule, accepted VALID and eligible known-item TEST metrics, runtime and peak memory, NON_FORMAL qualification | `wp4_evidence/wp4_final_closeout/wp4_final_results.json` (retained locally, outside this repository) |
| `wp5_summary.json` | Problem-OOV sensitivity (WP5-A), reference evaluation (WP5-E), migration audit (WP5-C), pyKT multi-KC structure (WP5-D) | `wp5_evidence/wp5_a_impl_comparison/wp5_a_final_results.json`, `wp5_evidence/wp5_final_closeout/wp5_final_results.json`, `wp5_evidence/wp5_f_g6_20261210_retry1/g6_pykt_multikc_structural.json` |
| `wp6_summary.json` | Matched streaming overhead (WP6-A) and learner-count scalability (WP6-C) | `wp6_evidence/wp6_a_matched_overhead_20261210/timed/aggregate.json`, `wp6_evidence/wp6_a_matched_overhead_20261210/closeout/wp6_a_closeout_results.json`, `wp6_evidence/wp6_c_learner_scalability_20261210_attempt3/timed/aggregate.json` |
| `wp7_summary.json` | Packaging and clean-venv sdist installation qualification (WP7-R2.5) | `wp7_evidence/wp7_r25_final_closeout.md`, `wp7_evidence/r25_sdist_install_final_20261211_115321/logs/*.status.txt`, `wp7_evidence/r25_packaging_20261211_1025/dist/` |
| `g3_summary.json` | Matched GPU overhead (G-3): lightweight versus formal arm on one synthetic DKT-Q workload, plus CUDA correctness scope and limitations | The authoritative final G-3 fresh-lifecycle session summary (retained locally, outside this repository) |

## G-3 GPU overhead evidence

`g3_summary.json` is the sanitized public summary of the final G-3 profiling
session. It is the only authoritative session; earlier aborted or
shared-artifact sessions are not combined with it.

Workload: a synthetic ASSISTments-2017-schema dataset with 15,000
interactions (TRAIN 9,900, VALID 2,100, TEST 3,000), DKT-Q with embedding and
hidden dimension 64, seed 42, one epoch. Only the 12,000 TRAIN/VALID
interactions are measured scientific computation. Three technical repetitions
per arm ran in fresh child processes in the fixed interleaved order
`L, F, F, L, L, F`.

| Metric | Lightweight median | Formal median | Relative difference |
| --- | ---: | ---: | ---: |
| Wall-clock runtime (s) | 10.297 | 10.350 | +0.51% |
| Main-process peak working set (MiB) | 1224.7 | 1231.4 | +0.55% |
| CUDA peak allocated (MiB) | 36.38 | 36.38 | 0.00% |
| CUDA peak reserved (MiB) | 50.00 | 50.00 | 0.00% |

All six workers exited successfully and all 408 scientific consistency
assertions passed. All six repetitions produced identical initial and
selected model states, VALID metrics, and 2,100 VALID predictions. Each
formal repetition independently created fresh checkpoint, freeze manifest,
provenance, metadata, and training-log artifacts; no stale or shared
artifact was reused. TEST file bytes were hashed for manifest verification
in both arms, but no TEST rows were parsed, predicted, or scored.

These are descriptive measurements for one synthetic workload, one model,
one seed, and one GPU. No statistical significance, equivalence, universal
overhead bound, GPU-versus-CPU acceleration, real-data GPU performance, or
equal total process-level GPU memory is claimed. The CUDA allocated and
reserved values are PyTorch allocator statistics. CPU peak working set is
the main process lifetime peak, not an interval-specific or process-tree
measurement. The lightweight arm retains shared dataset verification and
checkpoint selection; it is not a completely audit-free PyTorch baseline.
The `source_identity.development_source` field records the development source
identity and is not a final release identity.

## Evidence levels

Numbers are labelled by how they were obtained:

- `measured`: produced by an executed run.
- `derived`: computed from measured results (for example a throughput
  ratio or a median over repeated timings).
- `recorded_identity`: an identity field read from a manifest or freeze
  document, not recomputed here.
- `synthetic`: produced on synthetic data, software evidence only.

## Boundaries

- The synthetic demo metrics are software-workflow evidence, not model
  performance.
- GPU overhead (G-3) is reported from a single synthetic DKT-Q workload on
  one GPU. It is descriptive only; see `g3_summary.json` and the G-3 section
  above for the limits. CUDA correctness is verified on the four bundled
  neural variants only, not as universal GPU support.
- Remote CI execution and PyPI publication are not claimed.
- Peak working set is the main Python process only; child processes are
  excluded.
- Single-seed results are reported without confidence intervals.
- The problem-OOV TEST differences are neither a demonstrated improvement
  nor a degradation.
