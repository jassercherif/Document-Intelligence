/* Documents: sidebar list, upload, processing, structure view. */

import { DOC_API, api, errorMessage } from "./api.js";
import {
    escapeHtml,
    fileBadge,
    formatDate,
    showConfirm,
    showToast
} from "./ui.js";
import { setActiveDocument } from "./qa.js";

const state = {
    documents: [],
    activeId: null
};

/* ---------------------------------------------------------
   PROCESSING AUTO-POLL
   While any document is "processing", poll the list until
   every document settles, then announce the outcomes.
--------------------------------------------------------- */

let pollTimer = null;
const previousStatuses = new Map();

function scheduleProcessingPoll() {
    if (pollTimer) return;

    pollTimer = setTimeout(async () => {
        pollTimer = null;
        await refreshDocuments({ keepSelection: true });
    }, 4000);
}

/* ---------------------------------------------------------
   SIDEBAR LIST
--------------------------------------------------------- */

function statusDotClass(status) {
    return (
        "status-dot-sm " +
        ({
            uploaded: "dot-uploaded",
            processing: "dot-processing",
            ready: "dot-ready",
            failed: "dot-failed"
        }[status] || "dot-uploaded")
    );
}

export async function refreshDocuments({ keepSelection = true } = {}) {
    const nav = document.getElementById("documentNav");

    try {
        const response = await api(DOC_API);

        if (!response.ok) throw new Error("Failed to load documents");

        const data = await response.json();
        state.documents = data.items || [];

        // Announce status transitions and keep polling while busy.
        let anyProcessing = false;

        for (const doc of state.documents) {
            const previous = previousStatuses.get(doc.id);

            if (previous === "processing" && doc.status !== previous) {
                if (doc.status === "ready") {
                    showToast(
                        '"' + doc.filename + '" finished processing.',
                        "success"
                    );
                } else if (doc.status === "failed") {
                    showToast(
                        '"' + doc.filename + '" failed to process.',
                        "error",
                        6000
                    );
                }
            }

            previousStatuses.set(doc.id, doc.status);

            if (doc.status === "processing") anyProcessing = true;
        }

        if (anyProcessing) scheduleProcessingPoll();

        const count = data.total || 0;
        document.getElementById("documentCount").textContent =
            count ? String(count) : "";

        if (!state.documents.length) {
            nav.innerHTML =
                '<div class="empty-state">No documents yet.<br>Upload one to get started.</div>';
            showWelcome();
            return;
        }

        nav.innerHTML = state.documents
            .map(
                (doc) => `
                <button class="document-nav-item${doc.id === state.activeId ? " active" : ""}" data-id="${doc.id}">
                    <span class="nav-ext">${fileBadge(doc.mime_type)}</span>
                    <span class="nav-body">
                        <strong>${escapeHtml(doc.filename)}</strong>
                        <small>
                            <span class="${statusDotClass(doc.status)}"></span>
                            ${escapeHtml(doc.status)} &middot; ${formatDate(doc.created_at)}
                        </small>
                    </span>
                </button>`
            )
            .join("");

        nav.querySelectorAll(".document-nav-item").forEach((item) => {
            item.addEventListener("click", () => selectDocument(item.dataset.id));
        });

        // Keep a valid selection after deletions/refreshes.
        const stillExists =
            keepSelection &&
            state.activeId &&
            state.documents.some((doc) => doc.id === state.activeId);

        if (!stillExists) {
            showWelcome();
        }
    } catch (error) {
        nav.innerHTML =
            '<div class="empty-state">' + escapeHtml(error.message) + "</div>";
    }
}

/* ---------------------------------------------------------
   VIEW SWITCHING
--------------------------------------------------------- */

function showWelcome() {
    state.activeId = null;
    setActiveDocument(null);
    document.getElementById("welcomeView").classList.remove("hidden");
    document.getElementById("detailView").classList.add("hidden");
}

function showDetail() {
    document.getElementById("welcomeView").classList.add("hidden");
    document.getElementById("detailView").classList.remove("hidden");
}

/* ---------------------------------------------------------
   DOCUMENT DETAIL
--------------------------------------------------------- */

async function selectDocument(documentId) {
    state.activeId = documentId;

    // Highlight immediately for responsiveness.
    document.querySelectorAll(".document-nav-item").forEach((item) => {
        item.classList.toggle("active", item.dataset.id === documentId);
    });

    const content = document.getElementById("detailView");
    content.classList.add("loading-dim");

    try {
        const response = await api(DOC_API + "/" + documentId);

        if (!response.ok) throw new Error("Could not load the document");

        const doc = await response.json();

        renderDetailHeader(doc);

        setActiveDocument(doc.id, doc.filename, doc.status);

        showDetail();

        if (doc.status === "ready") {
            renderStructure(doc.ingestion_report);
            loadChunkMap(doc.id);
        } else {
            document.getElementById("structureContent").classList.add("hidden");
            document.getElementById("structureEmpty").classList.remove("hidden");
        }

        switchTab("structure");
    } catch (error) {
        showToast(error.message, "error");
    } finally {
        content.classList.remove("loading-dim");
    }
}

function renderDetailHeader(doc) {
    document.getElementById("detailName").textContent = doc.filename;
    document.getElementById("detailExt").textContent = fileBadge(doc.mime_type);

    document.getElementById("detailMeta").innerHTML =
        'Uploaded ' + formatDate(doc.created_at) +
        (doc.ingestion_report && doc.ingestion_report.page_count
            ? " &middot; " + doc.ingestion_report.page_count + " pages"
            : "");

    const statusPill = document.getElementById("detailStatus");
    statusPill.textContent = doc.status;
    statusPill.className = "status-pill status-" + doc.status;

    const processButton = document.getElementById("processButton");
    const canProcess = doc.status === "uploaded" || doc.status === "failed";
    processButton.classList.toggle("hidden", !canProcess);
    processButton.disabled = false;
    processButton.textContent = "Process";
}

/* ---------------------------------------------------------
   STRUCTURE TAB
--------------------------------------------------------- */

const OUTLINE_SOURCE_LABEL = {
    existing: "Embedded TOC",
    typography: "Typography reconstruction",
    fallback: "Fallback (flat)"
};

function statCard(label, value, hint = "") {
    return (
        '<div class="stat-card">' +
            '<small>' + escapeHtml(label) + '</small>' +
            '<strong>' + value + '</strong>' +
            (hint ? '<em>' + escapeHtml(hint) + '</em>' : '') +
        '</div>'
    );
}

function renderStructure(report) {
    const contentEl = document.getElementById("structureContent");
    const emptyEl = document.getElementById("structureEmpty");

    if (!report) {
        contentEl.classList.add("hidden");
        emptyEl.classList.remove("hidden");
        return;
    }

    emptyEl.classList.add("hidden");
    contentEl.classList.remove("hidden");

    /* --- Stat cards ------------------------------------ */
    const sourceLabel = OUTLINE_SOURCE_LABEL[report.outline_source] ||
        report.outline_source;

    document.getElementById("statGrid").innerHTML =
        statCard("Outline", escapeHtml(sourceLabel),
            report.used_embedded_toc_branch ? "embedded TOC trusted" : "") +
        statCard("Validation",
            Math.round((report.validation?.score ?? 0) * 100) + "%",
            report.validation?.is_valid ? "outline accepted" : "recovered / fallback") +
        statCard("Chunks", report.chunking.chunk_count,
            report.chunking.strategy === "hierarchical" ? "hierarchical" : "flat windows") +
        statCard("Pages", report.page_count ?? "&ndash;",
            report.has_text ? "" : "scanned image PDF");

    /* --- Recovery timeline ------------------------------ */
    const timeline = document.getElementById("recoveryTimeline");
    const attempts = report.recovery_attempts || [];

    if (!attempts.length) {
        timeline.innerHTML =
            '<li class="timeline-item"><span class="timeline-badge accept">accepted</span>' +
            '<div>Embedded table of contents passed validation on the first pass.' +
            '</div></li>';
    } else {
        timeline.innerHTML = attempts
            .map((attempt) => {
                const action = attempt.action;
                const cls =
                    action === "accept" ? "accept" :
                    action === "fallback" ? "give-up" : "retry";
                const label =
                    action === "accept" ? "accepted" :
                    action === "fallback" ? "fallback" :
                    action.replace(/_/g, " ");

                return (
                    '<li class="timeline-item">' +
                        '<span class="timeline-badge ' + cls + '">' + label + '</span>' +
                        '<div class="timeline-body">' +
                            '<div class="attempt-detail">attempt ' + attempt.attempt_number +
                                ' &middot; threshold ' + attempt.heading_candidate_threshold +
                                ' &middot; max depth ' + attempt.max_level +
                                ' &middot; score ' + Math.round(attempt.validation_score * 100) + '%' +
                            '</div>' +
                            '<div class="attempt-reason">' + escapeHtml(attempt.reason) + '</div>' +
                        '</div>' +
                    '</li>'
                );
            })
            .join("");
    }

    /* --- Outline tree ----------------------------------- */
    document.getElementById("outlineSubtitle").textContent =
        Math.round((report.outline_confidence ?? 0) * 100) + "% outline confidence";

    document.getElementById("outlineTree").innerHTML =
        renderOutlineNodes(report.outline_tree || []);

    function renderOutlineNodes(nodes) {
        if (!nodes.length) {
            return '<div class="empty-state">No outline available (flat retrieval mode).</div>';
        }

        return (
            '<ul class="tree-level">' +
            nodes
                .map(
                    (node) =>
                        '<li class="tree-node">' +
                            '<span class="tree-label">' +
                                (node.numbering
                                    ? '<em>' + escapeHtml(node.numbering) + '</em> '
                                    : "") +
                                escapeHtml(node.title) +
                            '</span>' +
                            '<span class="tree-page">p.' + node.page_number + '</span>' +
                            renderOutlineNodes(node.children || []) +
                        '</li>'
                )
                .join("") +
            '</ul>'
        );
    }
}

/* Chunk map: lean projection from GET /documents/{id}/structure */
async function loadChunkMap(documentId) {
    const container = document.getElementById("chunkMap");

    container.innerHTML = "Loading chunks...";

    try {
        const response = await api(DOC_API + "/" + documentId + "/structure");

        if (!response.ok) throw new Error("Could not load structure");

        const data = await response.json();

        if (!data.items.length) {
            container.innerHTML =
                '<div class="empty-state">No chunks stored.</div>';
            return;
        }

        // Group consecutive chunks by breadcrumb.
        const groups = [];

        for (const item of data.items) {
            const last = groups[groups.length - 1];

            if (last && last.breadcrumb === item.breadcrumb) {
                last.count += 1;
                last.page_end = item.page_end;
            } else {
                groups.push({
                    breadcrumb: item.breadcrumb,
                    kind: item.kind,
                    heading: item.heading_title,
                    depth: item.depth,
                    count: 1,
                    page_start: item.page_start,
                    page_end: item.page_end
                });
            }
        }

        container.innerHTML = groups
            .map(
                (group) =>
                    '<div class="chunk-group depth-' + Math.min(group.depth, 4) + '">' +
                        '<div class="chunk-group-header">' +
                            '<span class="chunk-crumb">' + escapeHtml(group.breadcrumb || "(root)") + '</span>' +
                            '<span class="chunk-pages">p.' + group.page_start +
                                (group.page_end !== group.page_start
                                    ? '&ndash;' + group.page_end
                                    : "") + '</span>' +
                        '</div>' +
                        '<div class="chunk-group-meta">' +
                            group.count + ' chunk' + (group.count > 1 ? "s" : "") +
                            (group.heading ? ' &middot; ' + escapeHtml(group.heading) : "") +
                        '</div>' +
                    '</div>'
            )
            .join("");
    } catch (error) {
        container.innerHTML =
            '<div class="empty-state">' + escapeHtml(error.message) + '</div>';
    }
}

/* ---------------------------------------------------------
   PROCESS / DELETE
--------------------------------------------------------- */

async function processActiveDocument(button) {
    if (!state.activeId) return;

    button.disabled = true;
    button.textContent = "Processing...";

    showToast(
        "Processing: parsing, outline recovery, chunking, embedding...",
        "info",
        6000
    );

    try {
        const response = await api(
            DOC_API + "/" + state.activeId + "/process",
            { method: "POST" }
        );

        if (!response.ok) {
            throw new Error(
                await errorMessage(response, "Processing failed")
            );
        }

        const report = await response.json();

        showToast("Document processed successfully.", "success");
        await refreshDocuments();
        await selectDocument(state.activeId);
    } catch (error) {
        showToast(error.message, "error", 6000);
        button.disabled = false;
        button.textContent = "Process";
    }
}

async function deleteActiveDocument() {
    if (!state.activeId) return;

    const doc = state.documents.find((d) => d.id === state.activeId);

    const confirmed = await showConfirm({
        title: "Delete document?",
        text: '"' + (doc ? doc.filename : "This document") +
            '" and its chunks will be permanently removed.',
        icon: "\uD83D\uDCC1",
        confirmLabel: "Delete"
    });

    if (!confirmed) return;

    const previousId = state.activeId;

    const response = await api(DOC_API + "/" + previousId, {
        method: "DELETE"
    });

    if (!response.ok && response.status !== 204) {
        showToast(await errorMessage(response, "Delete failed"), "error");
        return;
    }

    showToast("Document deleted.", "success");
    state.activeId = null;
    await refreshDocuments();
}

/* ---------------------------------------------------------
   UPLOAD
--------------------------------------------------------- */

let pendingFile = null;

function initUploadZone() {
    const zone = document.getElementById("uploadZone");
    const input = document.getElementById("fileInput");
    const previewRow = document.getElementById("uploadPreviewRow");
    const feedback = document.getElementById("uploadFeedback");
    const nameEl = document.getElementById("selectedFileName");

    function onFileSelected(file) {
        pendingFile = file;
        nameEl.textContent = file.name;
        previewRow.classList.remove("hidden");
        zone.classList.add("compact");
        feedback.classList.add("hidden");
    }

    function resetUpload() {
        pendingFile = null;
        input.value = "";
        previewRow.classList.add("hidden");
        zone.classList.remove("compact");
        feedback.classList.add("hidden");
    }

    zone.addEventListener("click", () => input.click());
    zone.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") input.click();
    });

    input.addEventListener("change", () => {
        if (input.files.length) {
            onFileSelected(input.files[0]);
            input.value = "";
        }
    });

    zone.addEventListener("dragover", (event) => {
        event.preventDefault();
        zone.classList.add("upload-zone-active");
    });

    zone.addEventListener("dragleave", () => {
        zone.classList.remove("upload-zone-active");
    });

    zone.addEventListener("drop", (event) => {
        event.preventDefault();
        zone.classList.remove("upload-zone-active");
        if (event.dataTransfer.files.length) {
            onFileSelected(event.dataTransfer.files[0]);
        }
    });

    document.getElementById("clearFileButton").addEventListener("click", (event) => {
        event.stopPropagation();
        resetUpload();
    });

    document.getElementById("uploadButton").addEventListener("click", async (event) => {
        event.stopPropagation();

        if (!pendingFile) return;

        const file = pendingFile;
        const formData = new FormData();
        formData.append("file", file);

        feedback.textContent = "Uploading " + file.name + "...";
        feedback.className = "upload-feedback info";
        feedback.classList.remove("hidden");

        try {
            const response = await api(DOC_API, {
                method: "POST",
                body: formData
            });

            if (!response.ok) {
                throw new Error(
                    await errorMessage(response, "Upload failed")
                );
            }

            const doc = await response.json();

            feedback.textContent = "Uploaded: " + doc.filename;
            feedback.className = "upload-feedback success";

            resetUpload();
            await refreshDocuments();
            await selectDocument(doc.id);

        } catch (error) {
            feedback.textContent = error.message;
            feedback.className = "upload-feedback error";
        }
    });
}

/* ---------------------------------------------------------
   TABS + INIT
--------------------------------------------------------- */

export function switchTab(tabName) {
    document.querySelectorAll(".tab").forEach((tab) => {
        tab.classList.toggle("active", tab.dataset.tab === tabName);
    });
    document.querySelectorAll(".tab-pane").forEach((pane) => {
        pane.classList.toggle("active", pane.id === "tab-" + tabName);
    });
}

export function initDocuments() {
    initUploadZone();

    document.getElementById("processButton").addEventListener("click", (event) => {
        processActiveDocument(event.currentTarget);
    });

    document
        .getElementById("deleteButton")
        .addEventListener("click", deleteActiveDocument);

    document.querySelectorAll(".tab").forEach((tab) => {
        tab.addEventListener("click", () => switchTab(tab.dataset.tab));
    });
}
