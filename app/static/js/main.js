/* Application entry point: wires modules together and boots. */

import { clearTokens, getAccessToken, setSessionExpiredHandler } from "./api.js";
import { initAuth, logout, showAuth, showApp } from "./auth.js";
import {
    initDocuments,
    refreshDocuments
} from "./documents.js";
import { initQA } from "./qa.js";
import { initConfirmModal } from "./ui.js";

function boot() {
    initConfirmModal();

    initAuth(async () => {
        showApp();
        await refreshDocuments();
    });

    initDocuments();
    initQA();

    // Silent-expiry: any 401 that survives refresh returns to auth.
    setSessionExpiredHandler(() => {
        if (!document.getElementById("authView").classList.contains("hidden")) {
            return;
        }

        showAuth();
        logout();
    });

    if (getAccessToken()) {
        showApp();
        refreshDocuments();
    }
}

boot();

/* ---------------------------------------------------------
   LIVE SYSTEM STATUS
   Pings /health so the topbar indicator reflects reality
   instead of a hardcoded "System Ready" label.
--------------------------------------------------------- */

const HEALTH_POLL_MS = 30000;

async function checkHealth() {
    const status = document.getElementById("systemStatus");
    const label = document.getElementById("systemStatusText");

    if (!status || !label) return;

    try {
        const response = await fetch("/health", { cache: "no-store" });

        const healthy = response.ok;
        const data = healthy ? await response.json() : null;

        status.classList.toggle("status-down", !healthy);
        status.classList.toggle("status-up", healthy);
        label.textContent =
            healthy && data && data.status === "ok"
                ? "System Ready"
                : "Degraded";
    } catch (_) {
        status.classList.add("status-down");
        status.classList.remove("status-up");
        label.textContent = "Offline";
    }
}

checkHealth();
setInterval(checkHealth, HEALTH_POLL_MS);
