/* API layer: token storage + authorized fetch with silent refresh. */

export const AUTH_API = "/auth";
export const DOC_API = "/documents";
export const CONV_API = "/conversations";

export function saveTokens(data) {
    localStorage.setItem("access_token", data.access_token);
    localStorage.setItem("refresh_token", data.refresh_token);
}

export function clearTokens() {
    localStorage.removeItem("access_token");
    localStorage.removeItem("refresh_token");
}

export function getAccessToken() {
    return localStorage.getItem("access_token");
}

let onSessionExpired = null;

export function setSessionExpiredHandler(handler) {
    onSessionExpired = handler;
}

/**
 * Fetch with Bearer auth; transparently refreshes once on 401.
 * Throws Error(message) on final failure.
 */
export async function api(url, options = {}) {
    const token = getAccessToken();

    let response = await fetch(url, {
        ...options,
        headers: {
            ...(options.headers || {}),
            "Authorization": "Bearer " + token
        }
    });

    if (response.status !== 401) return response;

    const refreshToken = localStorage.getItem("refresh_token");

    if (!refreshToken) {
        clearTokens();
        if (onSessionExpired) onSessionExpired();
        throw new Error("Session expired");
    }

    const refreshResponse = await fetch(AUTH_API + "/refresh", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ refresh_token: refreshToken })
    });

    if (!refreshResponse.ok) {
        clearTokens();
        if (onSessionExpired) onSessionExpired();
        throw new Error("Session expired");
    }

    saveTokens(await refreshResponse.json());

    response = await fetch(url, {
        ...options,
        headers: {
            ...(options.headers || {}),
            "Authorization": "Bearer " + getAccessToken()
        }
    });

    return response;
}

/** Extract a human-readable message from a failed Response. */
export async function errorMessage(response, fallback) {
    try {
        const data = await response.json();
        if (typeof data.detail === "string") return data.detail;
        if (Array.isArray(data.detail) && data.detail.length) {
            const first = data.detail[0];
            return first.msg || fallback;
        }
    } catch (_) { /* body was not JSON */ }

    return fallback;
}

/**
 * Read an SSE-style stream (POST, so fetch-based rather than
 * EventSource) and invoke `onEvent` for every parsed JSON envelope.
 *
 * Lines must look like `data: <json>`. Resolves when the stream
 * closes; throws `Error` when the response status is not OK or the
 * stream itself fails. Auth + silent refresh reuse `api`.
 */
export async function apiStream(url, options = {}, onEvent) {
    const response = await api(url, {
        ...options,
        headers: {
            ...(options.headers || {}),
            "Accept": "text/event-stream"
        }
    });

    if (!response.ok) {
        throw new Error(await errorMessage(response, "Question failed"));
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });

        let lineEnd;

        // Each SSE event ends with a blank line; parse every complete
        // `data: ...` line as it arrives so the UI updates live.
        while ((lineEnd = buffer.indexOf("\n")) !== -1) {
            const line = buffer.slice(0, lineEnd).trim();
            buffer = buffer.slice(lineEnd + 1);

            if (!line.startsWith("data:")) continue;

            onEvent(JSON.parse(line.slice(5).trim()));
        }
    }
}
