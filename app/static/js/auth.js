/* Authentication flows + session management UI. */

import {
    AUTH_API,
    api,
    clearTokens,
    saveTokens
} from "./api.js";
import { escapeHtml, showConfirm, showToast } from "./ui.js";

const authView = () => document.getElementById("authView");
const appView = () => document.getElementById("appView");

export function showApp() {
    authView().classList.add("hidden");
    appView().classList.remove("hidden");
}

export function showAuth() {
    appView().classList.add("hidden");
    authView().classList.remove("hidden");
}

/* ---------------------------------------------------------
   LOGIN / REGISTER
--------------------------------------------------------- */

function initAuthForms(onAuthenticated) {
    const loginForm = document.getElementById("loginForm");
    const registerForm = document.getElementById("registerForm");
    const switchButton = document.getElementById("switchButton");
    const switchText = document.getElementById("switchText");
    const message = document.getElementById("message");

    const formLabel = document.getElementById("formLabel");
    const formTitle = document.getElementById("formTitle");
    const formSubtitle = document.getElementById("formSubtitle");

    const showMessage = (text, type = "error") => {
        message.textContent = text;
        message.className = "message " + type;
        setTimeout(() => message.classList.add("hidden"), 5000);
    };

    switchButton.addEventListener("click", () => {
        const showingLogin = !loginForm.classList.contains("hidden");

        loginForm.classList.toggle("hidden");
        registerForm.classList.toggle("hidden");
        message.classList.add("hidden");

        if (showingLogin) {
            formLabel.textContent = "CREATE YOUR ACCOUNT";
            formTitle.textContent = "Start building intelligence";
            formSubtitle.textContent =
                "Create an account and access your document workspace.";
            switchText.textContent = "Already have an account?";
            switchButton.textContent = "Sign in";
        } else {
            formLabel.textContent = "WELCOME BACK";
            formTitle.textContent = "Sign in to continue";
            formSubtitle.textContent =
                "Access your intelligent document workspace.";
            switchText.textContent = "Don't have an account?";
            switchButton.textContent = "Create one";
        }
    });

    loginForm.addEventListener("submit", async (event) => {
        event.preventDefault();

        const button = document.getElementById("loginButton");
        const email = document.getElementById("loginEmail").value;
        const password = document.getElementById("loginPassword").value;

        button.disabled = true;
        button.querySelector("span").textContent = "Signing in...";

        try {
            const body = new URLSearchParams();
            body.append("username", email);
            body.append("password", password);

            const response = await fetch(AUTH_API + "/login", {
                method: "POST",
                headers: { "Content-Type": "application/x-www-form-urlencoded" },
                body
            });

            const data = await response.json();

            if (!response.ok) throw new Error(data.detail || "Unable to sign in");

            saveTokens(data);
            onAuthenticated();

        } catch (error) {
            showMessage(error.message || "Something went wrong");
        } finally {
            button.disabled = false;
            button.querySelector("span").textContent = "Sign in";
        }
    });

    registerForm.addEventListener("submit", async (event) => {
        event.preventDefault();

        const button = document.getElementById("registerButton");

        button.disabled = true;
        button.querySelector("span").textContent = "Creating account...";

        const payload = {
            name: document.getElementById("registerName").value,
            email: document.getElementById("registerEmail").value,
            password: document.getElementById("registerPassword").value
        };

        try {
            const response = await fetch(AUTH_API + "/register", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload)
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.detail || "Unable to create account");
            }

            showToast("Account created. You can sign in now.", "success");
            registerForm.reset();
            setTimeout(() => switchButton.click(), 600);

        } catch (error) {
            showMessage(error.message || "Something went wrong");
        } finally {
            button.disabled = false;
            button.querySelector("span").textContent = "Create account";
        }
    });
}

/* ---------------------------------------------------------
   LOGOUT
--------------------------------------------------------- */

export async function logout() {
    const refreshToken = localStorage.getItem("refresh_token");

    try {
        if (refreshToken) {
            await fetch(AUTH_API + "/logout", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ refresh_token: refreshToken })
            });
        }
    } finally {
        clearTokens();
        showAuth();
    }
}

/* ---------------------------------------------------------
   SESSIONS MODAL
--------------------------------------------------------- */

function initSessions() {
    const sessionsPanel = document.getElementById("sessionsPanel");
    const sessionsList = document.getElementById("sessionsList");

    document
        .getElementById("sessionsButton")
        .addEventListener("click", async () => {
            sessionsPanel.classList.remove("hidden");
            sessionsList.innerHTML =
                '<div class="empty-state">Loading sessions...</div>';

            try {
                const response = await api(AUTH_API + "/sessions");

                if (!response.ok) throw new Error("Unable to load sessions");

                const sessions = await response.json();

                if (!sessions.length) {
                    sessionsList.innerHTML =
                        '<div class="empty-state">No active sessions found.</div>';
                    return;
                }

                sessionsList.innerHTML = sessions
                    .map(
                        (session) => `
                        <div class="session-item">
                            <div class="session-info">
                                <strong>${session.is_current ? "Current Session" : "Active Session"}</strong>
                                <span>${escapeHtml(session.user_agent || "Unknown device")}</span>
                                <small>${escapeHtml(session.ip_address || "Unknown location")}</small>
                            </div>
                            ${!session.is_current
                                ? '<button class="revoke-button" data-id="' + session.id + '">Revoke</button>'
                                : '<span class="current-badge">Current</span>'
                            }
                        </div>`
                    )
                    .join("");

                sessionsList.querySelectorAll(".revoke-button").forEach((button) => {
                    button.addEventListener("click", async () => {
                        const id = button.dataset.id;
                        const confirmed = await showConfirm({
                            title: "Revoke session?",
                            text: "This will immediately terminate that session.",
                            icon: "\u26A0",
                            confirmLabel: "Revoke"
                        });

                        if (!confirmed) return;

                        button.disabled = true;
                        button.textContent = "...";

                        const response = await api(AUTH_API + "/sessions/" + id, {
                            method: "DELETE"
                        });

                        if (response.ok || response.status === 204) {
                            button.closest(".session-item").remove();

                            if (!sessionsList.querySelector(".session-item")) {
                                sessionsList.innerHTML =
                                    '<div class="empty-state">No active sessions found.</div>';
                            }
                        } else {
                            button.disabled = false;
                            button.textContent = "Revoke";
                            showToast("Could not revoke the session.", "error");
                        }
                    });
                });
            } catch (error) {
                sessionsList.innerHTML =
                    '<div class="empty-state">' + escapeHtml(error.message) + "</div>";
            }
        });

    document
        .getElementById("closeSessionsButton")
        .addEventListener("click", () => sessionsPanel.classList.add("hidden"));

    document
        .getElementById("logoutAllButton")
        .addEventListener("click", async () => {
            const confirmed = await showConfirm({
                title: "Logout from all devices?",
                text: "This will terminate every active session, including this one.",
                icon: "\u26A0",
                confirmLabel: "Logout All"
            });

            if (!confirmed) return;

            try {
                await api(AUTH_API + "/logout-all", { method: "POST" });
            } finally {
                clearTokens();
                sessionsPanel.classList.add("hidden");
                showAuth();
            }
        });
}

export function initAuth(onAuthenticated) {
    initAuthForms(onAuthenticated);
    initSessions();

    // Password visibility toggles.
    document.querySelectorAll(".password-toggle").forEach((button) => {
        button.addEventListener("click", () => {
            const input = document.getElementById(button.dataset.target);
            const isPassword = input.type === "password";
            input.type = isPassword ? "text" : "password";
            button.textContent = isPassword ? "Hide" : "Show";
        });
    });

    document.getElementById("logoutButton").addEventListener("click", logout);
}
