"""Temporary full-stack e2e: real PDF through the live API.

Boots uvicorn, then exercises: register -> login -> upload ->
process -> structure -> ask. Prints an evidence trail and deletes
nothing (caller cleans up).
"""

import io
import sys
import time
import uuid

import httpx

BASE = "http://127.0.0.1:8000"
PDF_PATH = r"app/data/Auto Parts Retail_documentation.pdf"


def main() -> int:
    client = httpx.Client(base_url=BASE, timeout=180.0)

    # -- liveness -----------------------------------------------------
    for _ in range(60):
        try:
            if client.get("/docs").status_code == 200:
                break
        except Exception:
            pass
        time.sleep(0.5)
    else:
        print("FAIL: server did not come up")
        return 1
    print("1. server up")

    # -- register + login ----------------------------------------------
    email = f"e2e-{uuid.uuid4().hex[:10]}@example.com"
    password = "Str0ngPassw0rd!"

    r = client.post(
        "/auth/register",
        json={"name": "E2E Runner", "email": email, "password": password},
    )
    assert r.status_code == 201, (r.status_code, r.text)
    print("2. registered", email)

    r = client.post(
        "/auth/login", data={"username": email, "password": password}
    )
    assert r.status_code == 200, (r.status_code, r.text)
    token = r.json()["access_token"]
    client.headers["Authorization"] = f"Bearer {token}"
    print("3. logged in")

    # -- upload the real PDF -------------------------------------------
    with open(PDF_PATH, "rb") as fh:
        r = client.post(
            "/documents",
            files={"file": ("Auto Parts Retail_documentation.pdf", fh,
                            "application/pdf")},
        )
    if r.status_code == 400 and "already exists" in r.text:
        # A previous run uploaded the same bytes; reuse that row.
        r_list = client.get("/documents")
        assert r_list.status_code == 200, r_list.text
        items = r_list.json().get("items", [])
        match = next(
            (d for d in items
             if d["filename"] == "Auto Parts Retail_documentation.pdf"),
            None,
        )
        assert match, "duplicate reported but document not found"
        doc_id = match["id"]
        print("4. reusing existing document:", doc_id)
    else:
        assert r.status_code == 201, (r.status_code, r.text)
        doc = r.json()
        doc_id = doc["id"]
        print("4. uploaded:", doc["filename"], "status:", doc["status"])

    # -- process (synchronous ingestion report) --------------------------
    r = client.post(f"/documents/{doc_id}/process")
    assert r.status_code == 200, (r.status_code, r.text[:2000])
    report = r.json()
    print("5. processed ->", report.get("document_status"))
    print("   outline:", {
        k: report.get(k)
        for k in ("outline_source", "outline_valid", "node_count")
        if k in report
    } or {k: v for k, v in report.items() if "outline" in str(k).lower()})

    # -- structure -------------------------------------------------------
    r = client.get(f"/documents/{doc_id}/structure")
    assert r.status_code == 200, (r.status_code, r.text[:500])
    structure = r.json()
    titles = [
        node.get("title", "")
        for node in structure.get("nodes", [])
    ]
    print("6. structure roots:", titles)

    # -- ask ---------------------------------------------------------------
    r = client.post(
        f"/documents/{doc_id}/ask",
        json={"question": "How many fields does the Car_Part object have?"},
    )
    assert r.status_code == 200, (r.status_code, r.text[:2000])
    answer = r.json()
    print("7. ask status:", answer.get("status"), "| confidence:",
          answer.get("confidence"))
    print("   answer:", (answer.get("answer") or "")[:300])
    attempts = answer.get("attempts") or []
    if attempts:
        a = attempts[-1]
        print("   last attempt: method=%s scope=%s top_k=%s" % (
            a.get("method"), a.get("section_scope"), a.get("top_k")))

    ok = answer.get("status") in ("succeeded", "accepted")
    print("E2E", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
