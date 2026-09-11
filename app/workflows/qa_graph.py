"""LangGraph orchestration of the document QA workflow.

Replaces the hand-rolled `while True` loop of the original workflow
with an explicit, inspectable state graph:

    START
      |
      v
    retrieve ---> generate ---> validate ---> plan
      ^                                      |   |
      |                                      |   +--> accept (grounded answer)
      |                                      |
      +-- apply <--------------------------- (retry / widen / narrow / hybrid)
                                                     |
                                                     +----> give_up (honest I-don't-know)

`plan` runs the exact same `AnswerRetryPlanner` used before, so the
recovery policy is unchanged. The graph adds three things the loop
did not have out of the box:

    * a named node per stage (observability / per-stage progress via
      `stream_mode="updates"`),
    * `astream` support so the API can push live "retrieving /
      validating / retrying" progress to the client instead of a
      blocked spinner,
    * an explicit `apply` boundary where a retry's *concretely
      different* scope / method / model is materialized before the
      next retrieval, keeping the no-repetition invariant visually
      auditable.

The graph is DB-free and LLM-free at build time: every node closure
captures the injected `RetrievalService`, `GenerationService`,
`AnswerValidator` and `AnswerRetryPlanner`, so unit tests can compile
and `ainvoke` the graph with fakes and zero network.
"""
from __future__ import annotations

from typing import Any, AsyncIterator, TypedDict

from langgraph.graph import END, START, StateGraph

from app.providers.llm.router import LLMRouter, LLMTask, llm_router
from app.services.generation.generation_service import GenerationService
from app.services.generation.prompt_rules import ConversationTurn
from app.services.generation.schemas import AnswerContract
from app.services.retrieval.retrieval_service import RetrievalService
from app.services.retrieval.schemas import (
    IndexedChunk,
    RetrievalMethod,
    RetrievalScope,
    RetrievedChunk,
)
from app.services.validation.answer_validator import AnswerValidator
from app.services.validation.retry_planner import (
    AnswerRecoveryActionType,
    AnswerRetryPlanner,
    AnswerRecoveryDecision,
)
from app.services.validation.schemas import AnswerValidationResult
from app.workflows.schemas import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    QAAttempt,
    QAOutcome,
)

NODE_RETRIEVE = "retrieve"
NODE_GENERATE = "generate"
NODE_VALIDATE = "validate"
NODE_PLAN = "plan"
NODE_APPLY = "apply"
NODE_ACCEPT = "accept"
NODE_GIVE_UP = "give_up"


class QAState(TypedDict, total=False):
    """Per-question state threaded through the graph.

    All fields are replaced on update (default LangGraph last-value
    channels); list fields are returned in full by the node that owns
    them, never appended via reducers, so every attempt is fully
    described by the state snapshot.
    """

    # Input surface (set once before `ainvoke`).
    question: str
    history: list[ConversationTurn] | None
    chunks: list[IndexedChunk]
    has_hierarchy: bool
    top_k: int
    available_section_paths: list[tuple[str, ...]]

    # Live retrieval / generation configuration (mutated by `apply`).
    attempt_number: int
    method: RetrievalMethod
    scope: RetrievalScope
    model: str

    # Per-attempt results.
    evidence: list[RetrievedChunk]
    answer: AnswerContract | None
    validation: AnswerValidationResult | None
    decision: AnswerRecoveryDecision | None
    attempts: list[QAAttempt]

    # Terminal outcome, set by `accept` / `give_up`.
    outcome: QAOutcome | None


def _initial_state(
    *,
    chunks: list[IndexedChunk],
    has_hierarchy: bool,
    question: str,
    top_k: int,
    history: list[ConversationTurn] | None,
    router: LLMRouter | None = None,
) -> QAState:
    available_section_paths = sorted(
        {c.section_path for c in chunks if c.section_path}
    )

    return QAState(
        question=question,
        history=history,
        chunks=chunks,
        has_hierarchy=has_hierarchy,
        top_k=top_k,
        available_section_paths=available_section_paths,
        attempt_number=1,
        method=(
            RetrievalMethod.HIERARCHICAL
            if has_hierarchy
            else RetrievalMethod.HYBRID
        ),
        scope=RetrievalScope(top_k=top_k),
        model=(router or llm_router).get_model(
            LLMTask.GENERATION
        ),
        evidence=[],
        answer=None,
        validation=None,
        decision=None,
        attempts=[],
        outcome=None,
    )


def build_qa_graph(
    *,
    retrieval_service: RetrievalService,
    generation_service: GenerationService,
    answer_validator: AnswerValidator,
    retry_planner: AnswerRetryPlanner,
    router: LLMRouter,
) -> Any:
    """Build and compile the QA state graph.

    Node logic mirrors the original `DocumentQAWorkflow.run` loop
    exactly; only the scheduling mechanism changed.
    """

    async def node_retrieve(state: QAState) -> dict[str, Any]:
        result = await retrieval_service.retrieve(
            chunks=state["chunks"],
            has_hierarchy=(
                state["method"] == RetrievalMethod.HIERARCHICAL
            ),
            question=state["question"],
            scope=state["scope"],
            route=(
                state["attempt_number"] == 1
                and state["method"] == RetrievalMethod.HIERARCHICAL
            ),
        )
        return {
            "scope": result.scope,
            "method": result.method,
            "evidence": result.chunks,
        }

    async def node_generate(state: QAState) -> dict[str, Any]:
        answer, _prompt = await generation_service.generate(
            state["question"],
            state["evidence"],
            model=state["model"],
            history=state.get("history") or None,
        )
        return {"answer": answer}

    def node_validate(state: QAState) -> dict[str, Any]:
        validation = answer_validator.validate(
            state["answer"],
            state["evidence"],
            question=state["question"],
            whole_document=not state["scope"].section_path_prefix,
        )
        return {"validation": validation}

    def node_plan(state: QAState) -> dict[str, Any]:
        validation = state["validation"]
        decision = retry_planner.plan(
            validation=validation,
            question=state["question"],
            current_scope=state["scope"],
            current_method=state["method"],
            current_model=state["model"],
            available_section_paths=state[
                "available_section_paths"
            ],
            attempt_number=state["attempt_number"],
        )

        attempts = state["attempts"] + [
            QAAttempt(
                attempt_number=state["attempt_number"],
                method=state["method"],
                scope=state["scope"],
                model=state["model"],
                evidence_count=len(state["evidence"]),
                answer=state["answer"],
                validation=validation,
                decision_action=decision.action.value,
                decision_reason=decision.reason,
            )
        ]

        return {"decision": decision, "attempts": attempts}

    def node_apply(state: QAState) -> dict[str, Any]:
        decision = state["decision"]
        scope = state["scope"]
        method = state["method"]
        model = state["model"]

        if decision.action == AnswerRecoveryActionType.SWITCH_TO_HYBRID:
            method = RetrievalMethod.HYBRID
            scope = RetrievalScope(
                top_k=scope.top_k,
                tried_prefixes=(
                    scope.tried_prefixes
                    | {scope.section_path_prefix}
                ),
            )
        else:
            if decision.next_scope is not None:
                scope = decision.next_scope
            if decision.next_model is not None:
                model = decision.next_model

        return {
            "method": method,
            "scope": scope,
            "model": model,
            "attempt_number": state["attempt_number"] + 1,
        }

    def node_accept(state: QAState) -> dict[str, Any]:
        return {
            "outcome": QAOutcome(
                question=state["question"],
                answer=state["answer"],
                succeeded=True,
                attempts=state["attempts"],
                final_evidence=state["evidence"],
            )
        }

    def node_give_up(state: QAState) -> dict[str, Any]:
        answer = state["answer"]
        forced = (
            answer
            if (
                answer is not None
                and answer.insufficient_evidence
                and answer.answer.strip()
            )
            else AnswerContract(
                answer=INSUFFICIENT_EVIDENCE_MESSAGE,
                citations=[],
                confidence="low",
                insufficient_evidence=True,
            )
        )
        return {
            "outcome": QAOutcome(
                question=state["question"],
                answer=forced,
                succeeded=False,
                attempts=state["attempts"],
                final_evidence=state["evidence"],
            )
        }

    def route_after_plan(state: QAState) -> str:
        action = state["decision"].action

        if action == AnswerRecoveryActionType.ACCEPT:
            return NODE_ACCEPT

        if action == AnswerRecoveryActionType.GIVE_UP:
            return NODE_GIVE_UP

        return NODE_APPLY

    builder = StateGraph(QAState)
    builder.add_node(NODE_RETRIEVE, node_retrieve)
    builder.add_node(NODE_GENERATE, node_generate)
    builder.add_node(NODE_VALIDATE, node_validate)
    builder.add_node(NODE_PLAN, node_plan)
    builder.add_node(NODE_APPLY, node_apply)
    builder.add_node(NODE_ACCEPT, node_accept)
    builder.add_node(NODE_GIVE_UP, node_give_up)

    builder.add_edge(START, NODE_RETRIEVE)
    builder.add_edge(NODE_RETRIEVE, NODE_GENERATE)
    builder.add_edge(NODE_GENERATE, NODE_VALIDATE)
    builder.add_edge(NODE_VALIDATE, NODE_PLAN)
    builder.add_conditional_edges(
        NODE_PLAN,
        route_after_plan,
        {
            NODE_ACCEPT: NODE_ACCEPT,
            NODE_GIVE_UP: NODE_GIVE_UP,
            NODE_APPLY: NODE_APPLY,
        },
    )
    builder.add_edge(NODE_APPLY, NODE_RETRIEVE)
    builder.add_edge(NODE_ACCEPT, END)
    builder.add_edge(NODE_GIVE_UP, END)

    return builder.compile()


def _scope_label(scope: RetrievalScope) -> str:
    return (
        " > ".join(scope.section_path_prefix)
        or "(whole document)"
    )


async def run_qa_graph(
    graph: Any,
    *,
    chunks: list[IndexedChunk],
    has_hierarchy: bool,
    question: str,
    top_k: int = 6,
    history: list[ConversationTurn] | None = None,
    router: LLMRouter | None = None,
) -> QAOutcome:
    """Run the graph to completion and return the terminal `QAOutcome`."""
    initial = _initial_state(
        chunks=chunks,
        has_hierarchy=has_hierarchy,
        question=question,
        top_k=top_k,
        history=history,
        router=router,
    )

    final = await graph.ainvoke(initial)

    outcome = final.get("outcome")

    if outcome is None:
        raise RuntimeError(
            "QA graph finished without a terminal outcome."
        )

    return outcome


async def stream_qa_graph(
    graph: Any,
    *,
    chunks: list[IndexedChunk],
    has_hierarchy: bool,
    question: str,
    top_k: int = 6,
    history: list[ConversationTurn] | None = None,
    router: LLMRouter | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Stream per-stage progress events for one question.

    Yields JSON-safe event dicts (`{"event": ...}`); the terminal
    event carries `outcome` (the live `QAOutcome`, consumed by the
    service layer to persist the conversation turn).
    """
    initial = _initial_state(
        chunks=chunks,
        has_hierarchy=has_hierarchy,
        question=question,
        top_k=top_k,
        history=history,
        router=router,
    )

    attempt: int = 0
    outcome: QAOutcome | None = None

    async for updates in graph.astream(
        initial, stream_mode="updates"
    ):
        for node, payload in updates.items():
            if node == NODE_RETRIEVE:
                attempt += 1
                yield {
                    "event": "retrieve",
                    "attempt": attempt,
                    "method": payload["method"].value,
                    "scope": _scope_label(payload["scope"]),
                }

            elif node == NODE_GENERATE:
                yield {"event": "generate", "attempt": attempt}

            elif node == NODE_VALIDATE:
                validation = payload["validation"]
                yield {
                    "event": "validate",
                    "attempt": attempt,
                    "is_valid": validation.is_valid,
                    "score": validation.score,
                }

            elif node == NODE_PLAN:
                decision = payload["decision"]
                yield {
                    "event": "decision",
                    "attempt": attempt,
                    "action": decision.action.value,
                    "reason": decision.reason,
                }

            elif node == NODE_APPLY:
                yield {
                    "event": "apply",
                    "attempt": attempt,
                    "method": payload["method"].value,
                    "scope": _scope_label(payload["scope"]),
                    "model": payload["model"],
                    "next_attempt": payload["attempt_number"],
                }

            elif node in (NODE_ACCEPT, NODE_GIVE_UP):
                outcome = payload["outcome"]
                yield {
                    "event": "final",
                    "outcome": outcome,
                    "question": outcome.question,
                    "succeeded": outcome.succeeded,
                    "answer": outcome.answer.answer,
                    "insufficient_evidence": (
                        outcome.answer.insufficient_evidence
                    ),
                }
            else:  # pragma: no cover - defensive for unknown nodes
                yield {"event": node, "node": node}

    if outcome is None:  # pragma: no cover - graph contract violation
        raise RuntimeError(
            "QA graph stream finished without a terminal outcome."
        )