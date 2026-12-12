"""server/vm_trigger.py: start the build VM from the web."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))

import vm_trigger  # noqa: E402


class FakeCompute:
    """Plays the metadata token server and the Compute API."""

    def __init__(self, status: str):
        self.status = status
        self.calls: list[tuple[str, str]] = []

    def __call__(self, req, timeout=None):
        url = req if isinstance(req, str) else req.full_url
        method = "GET" if isinstance(req, str) else req.get_method()
        self.calls.append((method, url))
        if "token" in url:
            body = {"access_token": "t", "expires_in": 3600}
        elif url.endswith("/start"):
            body = {"name": "op-1"}
        else:
            body = {"status": self.status}
        resp = io.BytesIO(json.dumps(body).encode())
        resp.__enter__ = lambda s=resp: s
        resp.__exit__ = lambda *a: None
        return resp


@pytest.fixture(autouse=True)
def _token(monkeypatch):
    monkeypatch.setattr(vm_trigger, "_token", lambda http: "t")


def _starts(fake):
    return [u for m, u in fake.calls if m == "POST" and u.endswith("/start")]


def test_a_stopped_vm_is_started():
    fake = FakeCompute("TERMINATED")
    out = vm_trigger.start(http=fake)
    assert out == {"vm": "myyukti", "status": "STARTING", "was": "TERMINATED"}
    assert _starts(fake) == [
        "https://compute.googleapis.com/compute/v1/projects/samriddhi-production"
        "/zones/asia-south1-c/instances/myyukti/start"]


@pytest.mark.parametrize("now", ["RUNNING", "STAGING", "PROVISIONING"])
def test_a_running_or_booting_vm_is_left_alone(now):
    fake = FakeCompute(now)
    assert vm_trigger.start(http=fake)["status"] == now
    assert _starts(fake) == []


def test_status_reports_the_vm_state():
    assert vm_trigger.status(http=FakeCompute("RUNNING")) == {
        "vm": "myyukti", "status": "RUNNING"}


def test_the_target_vm_comes_from_settings(monkeypatch):
    monkeypatch.setenv("AT_VM_PROJECT", "p")
    monkeypatch.setenv("AT_VM_ZONE", "z")
    monkeypatch.setenv("AT_VM_NAME", "n")
    fake = FakeCompute("TERMINATED")
    vm_trigger.start(http=fake)
    assert _starts(fake) == ["https://compute.googleapis.com/compute/v1"
                             "/projects/p/zones/z/instances/n/start"]


def test_no_identity_is_an_error_not_a_crash(monkeypatch):
    monkeypatch.setattr(vm_trigger, "_token", lambda http: None)
    with pytest.raises(RuntimeError, match="no Google identity"):
        vm_trigger.start(http=FakeCompute("TERMINATED"))


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("AT_VM_TRIGGER", raising=False)
    assert not vm_trigger.enabled()
    monkeypatch.setenv("AT_VM_TRIGGER", "on")
    assert vm_trigger.enabled()


def test_routes_answer_and_a_google_error_is_a_502(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    app = FastAPI()
    app.include_router(vm_trigger.router())
    c = TestClient(app)
    monkeypatch.setattr(vm_trigger, "start",
                        lambda: {"vm": "myyukti", "status": "STARTING"})
    monkeypatch.setattr(vm_trigger, "status",
                        lambda: {"vm": "myyukti", "status": "STAGING"})
    assert c.post("/api/vm/start").json()["status"] == "STARTING"
    assert c.get("/api/vm").json()["status"] == "STAGING"

    def boom():
        raise RuntimeError("Compute API 403 on GET")
    monkeypatch.setattr(vm_trigger, "status", boom)
    r = c.get("/api/vm")
    assert r.status_code == 502 and "403" in r.json()["detail"]
