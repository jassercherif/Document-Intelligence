"""Generation package: assembles a per-question prompt (base prompt +
rules) and calls the LLM for a typed, citation-carrying answer.

Mirrors the article "assemble each RAG generation prompt from a base
prompt plus the rules each question needs": `select_rules` picks
which rules apply to a given question/evidence pair, and
`PromptBuilder` renders base + rules + numbered sources into the
final prompt.
"""
