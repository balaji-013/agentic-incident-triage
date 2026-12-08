from fastapi.testclient import TestClient

from triage.api import create_app


def test_webhook_to_approval_flow(make_service):
    app = create_app(make_service())
    with TestClient(app) as client:
        assert client.get("/healthz").json()["status"] == "ok"

        alert = {
            "alert_name": "HighErrorRate",
            "service": "checkout-api",
            "summary": "5xx spike",
            "labels": {"env": "prod"},
        }
        resp = client.post("/alerts", json=alert)
        assert resp.status_code == 202
        iid = resp.json()["incident_id"]

        # Background task has run by the time TestClient returns.
        incident = client.get(f"/incidents/{iid}").json()
        assert incident["status"] == "awaiting_approval"
        assert incident["pending_approval"]["plan"]["action"] == "rollback"

        dup = client.post("/alerts", json=alert)
        assert dup.status_code == 200 and dup.json() == {"incident_id": iid, "created": False}

        done = client.post(f"/incidents/{iid}/decision", json={"approved": True, "approver": "sre"})
        assert done.status_code == 200 and done.json()["status"] == "resolved"

        again = client.post(f"/incidents/{iid}/decision", json={"approved": True, "approver": "sre"})
        assert again.status_code == 409

        assert client.get("/incidents/INC-NOPE").status_code == 404
        assert client.get("/incidents").json() == [{"incident_id": iid, "status": "resolved"}]


def test_invalid_alert_payload_rejected(make_service):
    with TestClient(create_app(make_service())) as client:
        assert client.post("/alerts", json={"service": "x"}).status_code == 422
