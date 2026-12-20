"""Start the build VM from the web: the "trigger it from the web" piece.

WHY
---
The agent pipeline runs on the VM (`myyukti`), started by its own cron
(`@reboot` + every 15 min, deploy/vm/README.md). The VM is stopped most of
the time - the owner's idle script powers it off 30 minutes after the work
ends - and a stopped VM runs no cron. So something that is ALWAYS on has to
start it: the website. Opening the Alpha Titans page (or pressing Build)
calls `POST /api/vm/start`; the page then polls `GET /api/vm` until the VM
is RUNNING. From there the VM's cron does the rest.

WHERE IT RUNS
-------------
On the always-on web server, never on the VM itself (a stopped VM cannot
start itself). Off unless `AT_VM_TRIGGER=on`, so the copy of this server on
the VM mounts nothing.

    AT_VM_TRIGGER=on
    AT_VM_PROJECT=samriddhi-production   (defaults shown)
    AT_VM_ZONE=asia-south1-c
    AT_VM_NAME=myyukti

Identity: the server's own Google service account (metadata server), or
`gcloud` on a workstation - the same `access_token` the rest of the code
uses. It needs compute.instances.get and compute.instances.start on the VM,
nothing else. Tokens are never logged or returned.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

API = ("https://compute.googleapis.com/compute/v1/projects/{project}"
       "/zones/{zone}/instances/{name}")
STOPPED = ("TERMINATED", "STOPPED", "SUSPENDED")
ON_ITS_WAY = ("PROVISIONING", "STAGING", "RUNNING", "REPAIRING")


def enabled() -> bool:
    return os.environ.get("AT_VM_TRIGGER", "off").lower() in ("on", "1", "yes")


def target() -> dict:
    return {"project": os.environ.get("AT_VM_PROJECT", "samriddhi-production"),
            "zone": os.environ.get("AT_VM_ZONE", "asia-south1-c"),
            "name": os.environ.get("AT_VM_NAME", "myyukti")}


def _token(http) -> str | None:
    from agents.tools.ai_music import access_token
    return access_token(http)


def _call(method: str, url: str, token: str, http) -> dict:
    req = urllib.request.Request(
        url, method=method, data=b"" if method == "POST" else None,
        headers={"Authorization": f"Bearer {token}"})
    try:
        with http(req, timeout=30) as r:
            body = r.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Compute API {e.code} on {method}") from None
    return json.loads(body or b"{}")


def status(http=urllib.request.urlopen) -> dict:
    """{"vm", "status"} - RUNNING, TERMINATED, STAGING, ..."""
    tok = _token(http)
    if not tok:
        raise RuntimeError("no Google identity on this server")
    t = target()
    vm = _call("GET", API.format(**t), tok, http)
    return {"vm": t["name"], "status": vm.get("status", "UNKNOWN")}


def start(http=urllib.request.urlopen) -> dict:
    """Start the VM if it is stopped; a no-op when it is up or booting."""
    tok = _token(http)
    if not tok:
        raise RuntimeError("no Google identity on this server")
    t = target()
    url = API.format(**t)
    now = _call("GET", url, tok, http).get("status", "UNKNOWN")
    if now in STOPPED:
        if http is urllib.request.urlopen:
            from agents.tools.spend_guard import check
            check(url, "VM start")
        _call("POST", url + "/start", tok, http)
        return {"vm": t["name"], "status": "STARTING", "was": now}
    return {"vm": t["name"], "status": now, "was": now}


def router():
    """FastAPI routes; mounted only when AT_VM_TRIGGER=on."""
    from fastapi import APIRouter, HTTPException
    r = APIRouter()

    @r.get("/api/vm")
    def vm_status():
        try:
            return status()
        except RuntimeError as e:
            raise HTTPException(502, str(e))

    @r.post("/api/vm/start")
    def vm_start():
        try:
            return start()
        except RuntimeError as e:
            raise HTTPException(502, str(e))

    return r


__all__ = ["enabled", "router", "start", "status", "target"]
