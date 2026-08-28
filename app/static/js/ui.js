/* UI primitives: escaping, toasts, confirm modal, formatters. */

export function escapeHtml(text) {
    return String(text)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
}

/* ---------------------------------------------------------
   TOASTS
--------------------------------------------------------- */

const toastStack = () => document.getElementById("toastStack");

export function showToast(message, type = "info", duration = 4200) {
    const toast = document.createElement("div");

    toast.className = "toast toast-" + type;
    toast.innerHTML =
        '<span class="toast-dot"></span>' +
        '<span class="toast-text">' + escapeHtml(message) + "</span>";

    toastStack().appendChild(toast);

    requestAnimationFrame(() => toast.classList.add("visible"));

    setTimeout(() => {
        toast.classList.remove("visible");
        setTimeout(() => toast.remove(), 300);
    }, duration);
}

/* ---------------------------------------------------------
   CONFIRMATION MODAL
--------------------------------------------------------- */

let confirmResolve = null;

function confirmElements() {
    return {
        modal: document.getElementById("confirmModal"),
        title: document.getElementById("confirmModalTitle"),
        text: document.getElementById("confirmModalText"),
        icon: document.getElementById("confirmModalIcon"),
        ok: document.getElementById("confirmModalOk"),
        cancel: document.getElementById("confirmModalCancel")
    };
}

/**
 * Promise-based confirmation dialog.
 * Returns true when confirmed.
 */
export function showConfirm({ title, text, icon = "?", confirmLabel = "Confirm" }) {
    const el = confirmElements();

    el.title.textContent = title;
    el.text.textContent = text;
    el.icon.textContent = icon;
    el.ok.textContent = confirmLabel;

    el.modal.classList.remove("hidden");

    return new Promise((resolve) => {
        confirmResolve = resolve;
    });
}

export function initConfirmModal() {
    const el = confirmElements();

    const settle = (value) => {
        el.modal.classList.add("hidden");
        if (confirmResolve) confirmResolve(value);
        confirmResolve = null;
    };

    el.ok.addEventListener("click", () => settle(true));
    el.cancel.addEventListener("click", () => settle(false));

    el.modal.addEventListener("click", (event) => {
        if (event.target === el.modal) settle(false);
    });
}

/* ---------------------------------------------------------
   FORMATTERS / SMALL BUILDERS
--------------------------------------------------------- */

export function formatDate(iso) {
    const date = new Date(iso);
    return date.toLocaleDateString(undefined, {
        year: "numeric",
        month: "short",
        day: "numeric"
    });
}

export function formatSize(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1048576) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / 1048576).toFixed(1) + " MB";
}

export function fileBadge(mime) {
    if (mime === "application/pdf") return "PDF";
    if (mime.includes("wordprocessingml")) return "DOC";
    return "TXT";
}

/** Shimmer placeholder block for async regions. */
export function shimmer(widths = [40, 100, 70]) {
    return (
        '<div class="shimmer-group" role="status">' +
        widths
            .map(
                (width) =>
                    '<div class="shimmer-line"' +
                    (width < 100
                        ? ' style="width:' + width + '%"'
                        : "") +
                    "></div>"
            )
            .join("") +
        "</div>"
    );
}
