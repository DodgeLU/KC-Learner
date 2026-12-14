# Configs

`ednet_corrected/protocol.json` is the frozen corrected-EdNet protocol
`ednet_corrected_publication_v1`. The CLI loads it by default.

`assistments2017/protocol.json` is the frozen historical ASSISTments 2017
protocol `ASSISTMENTS2017_MAIN_V1`. It is the default for the
`assistments2017` dataset and it uses the historical problem-OOV execution
semantics `legacy_problem_oov_sentinel_aliasing_v1`.

`assistments2017_oov_neutral/protocol.json` is the corrected ASSISTments 2017
protocol `ASSISTMENTS2017_MAIN_V1_OOV_NEUTRAL_V1`. It describes the same
dataset, split, vocabulary, known-item indexing, hyperparameters, seeds,
bundle rules, and metric eligibility, and it differs only in the
problem-OOV execution semantics `problem_oov_neutral_difficulty_v1`. It is
**not** the default protocol; it must be selected explicitly.

The corrected-EdNet cohort is the first 5000 learner ids in lexicographic
order over the unique user ids of the EdNet TRAIN union VALID split. Its
aggregate identity is recorded in `ednet_corrected/protocol.json` as
`dataset.cohort_sha256` (`d9bb296c...af9b`, SHA-256 of the newline-joined
ordered ids with no trailing newline). The ordered user-id list itself
carries real learner identifiers. It is generated locally as
`generated/ednet_kt1_corrected_v1/dev5000_users.txt`, is not packaged, and
is not part of the public tree. `ednet_dev5000_cohort.json` is a local
working copy of the same metadata and is not distributed either.

`project_c` is not part of this repository.
