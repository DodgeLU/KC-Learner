# Evaluation semantics

`evaluation_semantics_v1` is defined in
`src/kclearner/experiments/evaluation_semantics.py`. Freeze identity and
TEST evaluation both import that constant. It is a compatibility
boundary, not a package version and not a source-code hash.

Increment the version when a change alters metric definitions, metric
eligibility, TEST masking, OOV state behavior, sequential updates,
predict-before-update or bundle behavior, or checkpoint interpretation
that changes predictions.

Do not increment it for documentation, log formatting, timestamps, or
filesystem and path handling.

## The problem-OOV execution semantics are a separate dimension

The problem-OOV execution convention is **not** part of
`evaluation_semantics_v1`. It is selected by its own identifier
(`problem_oov_semantics_id`) and is bound into the run configuration, the
configuration hash, the freeze identity, and the TEST evaluation gate.

The reason is that the historical convention remains the default and remains
byte-for-byte reproducible. The corrected convention is an additional,
explicitly selected execution semantics with its own protocol identity. A
change of the OOV convention therefore changes the **experiment identity**
of the run, which the freeze identity already records, and it does not
change the meaning of the evaluation contract itself: the metric
definitions, the metric eligibility, the TEST masking, the predict-before-
update and bundle behaviour, and the checkpoint interpretation are the same
under both conventions.

Incrementing `evaluation_semantics_v1` would invalidate every existing
freeze manifest, including the historical ones, without adding any
discriminating power beyond the semantics identifier that is already
recorded and checked.
