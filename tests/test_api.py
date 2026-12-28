"""Run with:  pytest   (the database must be loaded first)"""

from fastapi.testclient import TestClient

from app.main import app


def client():
    return TestClient(app)


def test_health():
    with client() as c:
        r = c.get("/health")
        assert r.status_code == 200
        assert r.json()["orders_in_db"] == 80000


def test_order_id_formats_all_work():
    with client() as c:
        # '#' must be URL-encoded as %23, or the browser treats the rest as a page anchor
        for raw in ["100002", "ML-100002", "%23100002", "ml-100002"]:
            r = c.get(f"/orders/{raw}")
            assert r.status_code == 200, raw
            assert r.json()["order_id"] == 100002


def test_bad_order_id_is_rejected():
    with client() as c:
        assert c.get("/orders/abc").status_code == 422
        assert c.get("/orders/999999").status_code == 404


def test_orders_with_unknown_customer_are_not_lost():
    with client() as c:
        dq = c.get("/stats/data-quality").json()
        assert dq["orders_with_unknown_customer"] > 0
        listed = c.get("/orders", params={"limit": 1}).json()["total"]
        assert listed == dq["total_orders"]


def test_filters():
    with client() as c:
        r = c.get("/orders", params={"status": "unknown", "limit": 5}).json()
        assert r["total"] > 0
        assert all(o["status_code"] == 7 for o in r["items"])


def test_sql_injection_is_harmless():
    with client() as c:
        r = c.get("/orders", params={"customer_id": "C00001' OR '1'='1"})
        assert r.status_code == 200
        assert r.json()["total"] == 0
