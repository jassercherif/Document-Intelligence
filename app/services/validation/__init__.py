"""Answer validation package.

`AnswerValidator` is the answer-side equivalent of
`app.services.ingestion.outline_validator.OutlineValidator`: it
grounds a generated `AnswerContract` in the evidence it was given and
reports machine-readable issues. `AnswerRetryPlanner` is the
answer-side equivalent of `app.services.ingestion.recovery.RecoveryPlanner`:
given those issues, it decides what must concretely change (retrieval
scope, retrieval strategy, or model) before the next attempt --
turning validation from a terminal filter into an actual retry loop.
"""
