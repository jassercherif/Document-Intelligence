/* Question answering: chat thread, citations, retry timeline,
   durable conversations. */

import { CONV_API, DOC_API, api, apiStream } from "./api.js";
import { escapeHtml, shimmer } from "./ui.js";

const qaThread = () => document.getElementById("qaThread");
const askInput = () => document.getElementById("askInput");

let activeDocumentId = null;
let activeConversationId = null;

const METHOD_LABELS = {
    "HIERARCHICAL": "Hierarchical \u00b7 TOC",
    "HYBRID": "Hybrid \u00b7 BM25+vector"
};

function methodLabel(method) {
    return METHOD_LABELS[String(method || "").toUpperCase()]
        || (method || "unknown");
}

/* Raw text per rendered answer group, keyed by group id -- used by
   the Copy buttons without re-parsing the rendered HTML. */
const ANSWER_TEXTS = new Map();
let answerCounter = 0;

/* Starter questions shown when a document is ready but the thread
   is empty. Ordered from broad to specific to invite exploration. */
const SUGGESTED_QUESTIONS = [
    "What is this document about? Summarize it.",
    "What are the main sections or chapters?",
    "What are the key conclusions or recommendations?"
];

/* ---------------------------------------------------------
   LIFECYCLE
--------------------------------------------------------- */

export function setActiveDocument(documentId, filename, status) {
    const changed = activeDocumentId !== documentId;

    activeDocumentId = documentId;
    activeConversationId = null;

    if (!documentId) return;

    const ready = status === "ready";

    resetThread(
        ready
            ? "Ask anything about this document. Answers are validated " +
              "against retrieved sources before being shown."
            : "This document is not processed yet. Run Process first, " +
              "then ask your questions here.",
        ready ? SUGGESTED_QUESTIONS : null
    );

    document.getElementById("historySelect").value = "";

    if (changed) loadConversationHistory();
}

function resetThread(message, suggestions = null) {
    let html =
        '<div class="empty-state tall">' +
        escapeHtml(message) +
        "</div>";

    if (suggestions && suggestions.length) {
        html +=
            '<div class="suggestion-row" role="list">' +
            suggestions
                .map(
                    (question) =>
                        '<button type="button" role="listitem" ' +
                        'class="suggestion-chip" data-question="' +
                        escapeHtml(question) +
                        '">' +
                        escapeHtml(question) +
                        "</button>"
                )
                .join("") +
            "</div>";
    }

    qaThread().innerHTML = html;
}

/* ---------------------------------------------------------
   CONVERSATION HISTORY
--------------------------------------------------------- */

async function loadConversationHistory() {
    const select = document.getElementById("historySelect");

    select.innerHTML = '<option value="">Past conversations</option>';

    if (!activeDocumentId) return;

    try {
        const response = await api(
            CONV_API + "?document_id=" + activeDocumentId
        );

        if (!response.ok) return;

        const conversations = await response.json();

        for (const conversation of conversations) {
            const option = document.createElement("option");

            option.value = conversation.id;
            option.textContent =
                truncate(conversation.title || "Conversation", 42) +
                " (" + conversation.turn_count + ")";

            select.appendChild(option);
        }
    } catch (_) {
        /* History is a convenience; never block asking. */
    }
}

function truncate(text, max) {
    return text.length > max ? text.slice(0, max - 1) + "\u2026" : text;
}

async function loadConversation(conversationId) {
    qaThread().innerHTML = shimmer([40, 100, 70, 55]);

    try {
        const response = await api(CONV_API + "/" + conversationId);

        if (!response.ok) throw new Error("Could not load conversation");

        const conversation = await response.json();

        qaThread().innerHTML =
            conversation.messages.map(renderStoredMessage).join("");

        scrollThread();
    } catch (error) {
        qaThread().innerHTML =
            '<div class="empty-state">' + escapeHtml(error.message) + "</div>";
    }
}

/* ---------------------------------------------------------
   RENDERING: answers, citations, retry loop
--------------------------------------------------------- */

function citationCard(citation) {
    const meta = [];

    if (citation.breadcrumb) meta.push(escapeHtml(citation.breadcrumb));

    if (
        citation.page_start != null &&
        citation.page_end != null &&
        citation.breadcrumb
    ) {
        meta.push("p." + citation.page_start + "-" + citation.page_end);
    }

    return (
        '<div class="citation-item" id="citation-' + citation.source_id + '">' +
            '<span class="citation-source">[' + citation.source_id + "]" +
                (meta.length ? " " + meta.join(" &middot; ") : "") +
            "</span>" +
            '<blockquote class="citation-quote">&ldquo;' +
                escapeHtml(citation.quote || "") +
            "&rdquo;</blockquote>" +
        "</div>"
    );
}

function renderCitations(citations) {
    if (!citations || !citations.length) return "";

    return (
        '<div class="citation-list">' +
        citations.map(citationCard).join("") +
        "</div>"
    );
}

/** "[2]" markers -> clickable chips targeting the citation card. */
function linkCitationMarkers(text) {
    return escapeHtml(text).replace(
        /\[(\d+)\]/g,
        '<button type="button" class="citation-chip" ' +
            'data-target="citation-$1" title="Show source">$1</button>'
    );
}

function renderEvidence(evidence) {
    if (!evidence || !evidence.length) return "";

    const items = evidence
        .map((item, index) => {
            const pages =
                item.page_start != null && item.page_end != null
                    ? " &middot; p." + item.page_start + "-" + item.page_end
                    : "";

            return (
                '<li class="evidence-item">' +
                    '<div class="evidence-meta">' +
                        (index + 1) + ". " +
                        escapeHtml(item.breadcrumb || "(untitled section)") +
                        pages +
                    "</div>" +
                    '<div class="evidence-snippet">&ldquo;' +
                        escapeHtml(item.snippet || "") +
                    "&rdquo;</div>" +
                "</li>"
            );
        })
        .join("");

    return (
        '<details class="evidence-block">' +
            "<summary>Sources (" + evidence.length + ")</summary>" +
            '<ul class="evidence-list plain">' + items + "</ul>" +
        "</details>"
    );
}

function renderStrategyBadges(data) {
    let html = "";

    if (data.retrieval_method) {
        html +=
            '<span class="confidence-badge strategy">' +
            escapeHtml(methodLabel(data.retrieval_method)) +
            "</span>";
    }

    if (data.section_scope) {
        html +=
            '<span class="confidence-badge scope">' +
            escapeHtml(data.section_scope) +
            "</span>";
    }

    if (data.attempt_count > 1 && data.succeeded) {
        html +=
            '<span class="confidence-badge recovered">recovered after ' +
            data.attempt_count + " attempts</span>";
    }

    return html;
}

function renderAttempts(attempts) {
    if (!attempts || !attempts.length) return "";

    const items = attempts
        .map((attempt) => {
            const accepted = attempt.decision_action === "accept";
            const gaveUp = attempt.decision_action === "give_up";

            const badgeClass = accepted
                ? "accept"
                : gaveUp
                    ? "give-up"
                    : "retry";

            const label = accepted
                ? "accepted"
                : gaveUp
                    ? "gave up"
                    : "-> " + attempt.decision_action.replace(/_/g, " ");

            return (
                '<li class="timeline-item compact">' +
                    '<span class="timeline-badge ' + badgeClass + '">' + label + "</span>" +
                    '<div class="timeline-body">' +
                        '<div class="attempt-detail">attempt ' + attempt.attempt_number +
                            " &middot; " + escapeHtml(attempt.method) +
                            " &middot; scope: " + escapeHtml(attempt.section_scope) +
                            " &middot; top-" + attempt.top_k +
                            " &middot; validation " +
                            Math.round(attempt.validation_score * 100) + "%" +
                        "</div>" +
                        '<div class="attempt-reason">' +
                            escapeHtml(attempt.decision_reason) +
                        "</div>" +
                    "</div>" +
                "</li>"
            );
        })
        .join("");

    return (
        '<details class="attempts-block"' +
        (attempts.length > 1 ? " open" : "") +
        "><summary>Retry loop (" +
        attempts.length +
        " attempt" +
        (attempts.length > 1 ? "s" : "") +
        ')</summary><ul class="attempt-list plain">' +
        items +
        "</ul></details>"
    );
}

function renderAnswer(data) {
    /* Keep the raw answer text so the Copy button can put the exact
       string on the clipboard without re-parsing the DOM. */
    const groupId = "qa-group-" + String(++answerCounter);
    ANSWER_TEXTS.set(groupId, data.answer || "");

    let html = '<div class="qa-answer-group" id="' + groupId + '">';

    html +=
        '<div class="qa-question">Q &mdash; ' +
        escapeHtml(data.question) +
        "</div>";

    if (data.insufficient_evidence) {
        html +=
            '<div class="qa-answer insufficient">' +
            escapeHtml(
                data.answer ||
                    "I don't have enough grounded evidence in this " +
                    "document to answer that reliably."
            ) +
            "</div>";
    } else {
        html +=
            '<div class="qa-answer">' +
            linkCitationMarkers(data.answer) +
            "</div>";
        html += renderCitations(data.citations);
    }

    const recovered =
        data.attempts && data.attempts.length > 1 && data.succeeded;

    html +=
        '<div class="qa-meta">' +
            '<span class="confidence-badge confidence-' + data.confidence + '">' +
                data.confidence + " confidence</span>" +
            (data.succeeded
                ? '<span class="confidence-badge ok">grounded</span>'
                : '<span class="confidence-badge fail">not grounded</span>') +
            renderStrategyBadges({
                retrieval_method: data.retrieval_method,
                section_scope: data.section_scope,
                attempt_count: data.attempt_count,
                succeeded: data.succeeded
            }) +
            (data.answer
                ? '<button type="button" class="copy-answer-button" ' +
                  'data-copy-id="' + groupId + '" title="Copy answer">Copy</button>'
                : "") +
        "</div>";

    html += renderEvidence(data.evidence);
    html += renderAttempts(data.attempts);
    html += "</div>";

    return html;
}

/** Replay path: messages persisted in the conversation record. */
function renderStoredMessage(message) {
    if (message.role === "user") {
        return (
            '<div class="qa-question">Q &mdash; ' +
            escapeHtml(message.content) +
            "</div>"
        );
    }

    let html = "";

    if (message.insufficient_evidence || !message.content) {
        html +=
            '<div class="qa-answer insufficient">' +
            escapeHtml(
                message.content ||
                    "No grounded evidence was found for this question."
            ) +
            "</div>";
    } else {
        html +=
            '<div class="qa-answer">' +
            linkCitationMarkers(message.content) +
            "</div>";
        html += renderCitations(message.citations);
    }

    const confidence = message.confidence || "low";

    html +=
        '<div class="qa-meta">' +
            '<span class="confidence-badge confidence-' + confidence + '">' +
                confidence + " confidence</span>" +
            (message.succeeded
                ? '<span class="confidence-badge ok">grounded</span>'
                : '<span class="confidence-badge fail">not grounded</span>') +
            renderStrategyBadges({
                retrieval_method: message.retrieval_method,
                section_scope: message.section_scope,
                attempt_count: message.attempt_count,
                succeeded: message.succeeded
            }) +
        "</div>";

    return html;
}

function scrollThread() {
    const thread = qaThread();
    thread.scrollTop = thread.scrollHeight;
}

/* ---------------------------------------------------------
   ASKING
--------------------------------------------------------- */

async function askQuestion(event) {
    event.preventDefault();

    if (!activeDocumentId) return;

    const question = askInput().value.trim();

    if (!question) return;

    const submitButton = document.getElementById("askSubmitButton");

    submitButton.disabled = true;
    submitButton.textContent = "Thinking...";
    askInput().value = "";

    if (qaThread().querySelector(".empty-state")) {
        qaThread().innerHTML = "";
    }

    qaThread().insertAdjacentHTML(
        "beforeend",
        '<div class="qa-question pending">Q &mdash; ' +
            escapeHtml(question) +
            "</div>" +
            '<div id="qaPending" class="qa-progress" role="status">' +
                '<div class="progress-line active">' +
                    '<span class="progress-spinner"></span>' +
                    '<span id="progressLabel">Starting retrieval...</span>' +
                "</div>" +
            "</div>"
    );

    scrollThread();

    const progressNode = () =>
        document.getElementById("qaPending");

    const setLabel = (text) => {
        const node = document.getElementById("progressLabel");
        if (node) node.textContent = text;
        scrollThread();
    };

    const addProgressLine = (text) => {
        const node = progressNode();
        if (!node) return;
        node.insertAdjacentHTML(
            "beforeend",
            '<div class="progress-line">' +
                '<span class="progress-check"></span>' +
                "<span>" + escapeHtml(text) + "</span>" +
            "</div>"
        );
        scrollThread();
    };

    const removeProgress = () => {
        const node = progressNode();
        if (node) node.remove();
    };

    const restoreButton = () => {
        submitButton.disabled = false;
        submitButton.textContent = "Ask";
    };

    const finish = (response) => {
        removeProgress();
        restoreButton();
        activeConversationId = response.conversation_id;
        syncHistorySelect();
        qaThread().insertAdjacentHTML(
            "beforeend",
            renderAnswer(response)
        );
        scrollThread();
    };

    const payload = { question };

    if (activeConversationId) {
        payload.conversation_id = activeConversationId;
    }

    try {
        await apiStream(
            DOC_API + "/" + activeDocumentId + "/ask/stream",
            {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            },
            (event) => onStreamEvent(event, {
                setLabel,
                addProgressLine,
                finish
            })
        );

        // Defensive: stream ended without a terminal/final event.
        removeProgress();
        restoreButton();
    } catch (error) {
        removeProgress();
        restoreButton();

        qaThread().insertAdjacentHTML(
            "beforeend",
            '<div class="qa-answer error">' +
                escapeHtml(error.message || "Something went wrong") +
                "</div>"
        );

        scrollThread();
    }
}

/** Route one SSE progress envelope to the live-thread UI. */
function onStreamEvent(event, ui) {
    switch (event.event) {
        case "retrieve":
            ui.setLabel(
                "Retrieving evidence \u2014 " +
                methodLabel(event.method) +
                " \u00b7 scope: " +
                (event.scope_label || "(whole document)") +
                " \u00b7 " +
                event.evidence_count + " source" +
                (event.evidence_count === 1 ? "" : "s")
            );
            break;

        case "generate":
            ui.addProgressLine(
                "Composing answer with " + (event.model || "model")
            );
            ui.setLabel("Composing answer \u2026");
            break;

        case "validate":
            ui.setLabel(
                event.is_valid
                    ? "Grounded \u2014 validation " +
                      Math.round((event.score || 0) * 100) + "%"
                    : "Validation failed (" +
                      Math.round((event.score || 0) * 100) + "%)"
            );
            break;

        case "decision":
            if (event.action === "accept") {
                ui.setLabel("Accepted \u2014 finalizing answer");
            } else {
                ui.setLabel(
                    "Planning fix: " +
                    String(event.action || "??").replace(/_/g, " ") +
                    (event.next_scope_label
                        ? " \u2192 " + event.next_scope_label
                        : "")
                );
            }
            break;

        case "final":
            ui.finish(event.response);
            break;

        case "error":
            throw new Error(event.detail || "Question failed");
    }
}

async function syncHistorySelect() {
    if (!activeConversationId) return;

    const select = document.getElementById("historySelect");

    if (select.value === String(activeConversationId)) return;

    await loadConversationHistory();
    select.value = String(activeConversationId);
}

/* ---------------------------------------------------------
   INIT
--------------------------------------------------------- */

export function initQA() {
    document.getElementById("askForm").addEventListener("submit", askQuestion);

    const input = askInput();

    // Enter sends; Shift+Enter inserts a newline. Auto-grow up to 6 rows.
    input.addEventListener("keydown", (event) => {
        if (event.key === "Enter" && !event.shiftKey) {
            event.preventDefault();
            document.getElementById("askForm").requestSubmit();
        }
    });

    input.addEventListener("input", () => {
        input.style.height = "auto";
        input.style.height =
            Math.min(input.scrollHeight, 144) + "px";
    });

    document
        .getElementById("newThreadButton")
        .addEventListener("click", () => {
            activeConversationId = null;

            const select = document.getElementById("historySelect");
            select.value = "";

            resetThread(
                "New conversation started. Ask a question.",
                activeDocumentId ? SUGGESTED_QUESTIONS : null
            );
            input.focus();
        });

    document
        .getElementById("historySelect")
        .addEventListener("change", (event) => {
            const selected = event.target.value;

            if (!selected) {
                activeConversationId = null;
                resetThread(
                    "Ask anything about this document. Answers are validated " +
                    "against retrieved sources before being shown.",
                    SUGGESTED_QUESTIONS
                );
                return;
            }

            activeConversationId = selected;
            loadConversation(selected);
        });

    qaThread().addEventListener("click", (event) => {
        // Suggestion chip -> prefill and submit the question.
        const chip = event.target.closest(".suggestion-chip");

        if (chip) {
            input.value = chip.dataset.question || "";
            input.dispatchEvent(new Event("input"));
            document.getElementById("askForm").requestSubmit();
            return;
        }

        // Copy button -> clipboard, with transient "Copied" feedback.
        const copyButton = event.target.closest(".copy-answer-button");

        if (copyButton) {
            const text =
                ANSWER_TEXTS.get(copyButton.dataset.copyId) || "";

            navigator.clipboard?.writeText(text).then(() => {
                copyButton.textContent = "Copied";
                copyButton.classList.add("copied");
                setTimeout(() => {
                    copyButton.textContent = "Copy";
                    copyButton.classList.remove("copied");
                }, 1600);
            });
            return;
        }

        // Citation chip -> card navigation.
        const citationChip = event.target.closest(".citation-chip");

        if (!citationChip) return;

        const card = document.getElementById(
            citationChip.dataset.target
        );

        if (!card) return;

        card.scrollIntoView({ behavior: "smooth", block: "center" });

        card.classList.remove("flash");
        void card.offsetWidth; /* restart animation */
        card.classList.add("flash");
    });
}
