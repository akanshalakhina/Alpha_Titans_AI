// Opening the page starts the build VM (server/vm_trigger.py). When the
// server has AT_VM_TRIGGER off, /api/vm/start is 404 and this does nothing.
(function () {
  const POLL_MS = 10000;
  let banner = null;

  function show(text) {
    if (!banner) {
      banner = document.createElement("div");
      banner.id = "vmBanner";
      banner.setAttribute("role", "status");
      banner.style.cssText =
        "position:sticky;top:0;z-index:50;padding:8px 16px;font-size:14px;" +
        "background:#FAEEDA;color:#633806;border-bottom:1px solid #EF9F27;";
      document.body.prepend(banner);
    }
    banner.textContent = text;
  }

  function hide() {
    if (banner) { banner.remove(); banner = null; }
  }

  async function waitUntilRunning() {
    for (;;) {
      let s = null;
      try {
        const r = await fetch("/api/vm");
        if (r.ok) s = (await r.json()).status;
      } catch (e) { /* network blip: try again */ }
      if (s === "RUNNING") {
        show("Video engine is on. The agents pick up any waiting footage within a few minutes.");
        setTimeout(hide, 8000);
        return;
      }
      show("Starting the video engine… (about 1–2 minutes)" + (s ? " - " + s : ""));
      await new Promise(res => setTimeout(res, POLL_MS));
    }
  }

  window.addEventListener("load", async () => {
    try {
      const r = await fetch("/api/vm/start", { method: "POST" });
      if (r.status === 404) return;          // trigger not switched on here
      if (!r.ok) { show("Could not start the video engine (" + r.status + ")."); return; }
      const s = (await r.json()).status;
      if (s !== "RUNNING") waitUntilRunning();
    } catch (e) { /* offline: leave the page as it is */ }
  });
})();
