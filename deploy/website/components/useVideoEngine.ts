// Starts the build VM when the Alpha Titans page opens and waits until the
// video engine answers. Copy to components/ in the website repo and use:
//
//   const engine = useVideoEngine();           // "starting" | "ready" | "error"
//   {engine !== "ready" && <p>Starting the video engine… (about 1–2 minutes)</p>}
//   <button disabled={engine !== "ready"}>Build</button>
"use client";
import { useEffect, useState } from "react";

export type EngineState = "starting" | "ready" | "error";

export function useVideoEngine(pollMs = 10000): EngineState {
  const [state, setState] = useState<EngineState>("starting");
  useEffect(() => {
    let stop = false;
    (async () => {
      const r = await fetch("/api/alpha-titans/vm", { method: "POST" }).catch(() => null);
      if (!r || !r.ok) { setState("error"); return; }
      while (!stop) {
        const e = await fetch("/api/alpha-titans/api/jobs").catch(() => null);
        if (e && e.ok) { setState("ready"); return; }
        await new Promise(res => setTimeout(res, pollMs));
      }
    })();
    return () => { stop = true; };
  }, [pollMs]);
  return state;
}
