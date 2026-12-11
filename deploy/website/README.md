# Start myyukti when the Alpha Titans page opens

**Goal.** Opening https://www.mysamriddhi.com/alpha-titans (or pressing Build) starts the VM `myyukti` if it is stopped. Everything after the boot already works on its own:

- the VM's cron (`@reboot`, then every 15 min) runs the agent pipeline on every waiting day in `clean/`;
- finished videos go to `finished/`;
- the idle-shutdown script stops the VM 30 minutes after the work ends.

Today the page's engine calls (`/api/alpha-titans/api/jobs`) return 502 while the VM is stopped, and nothing starts it.

The start has to come from the always-on website, not from the VM: a stopped VM runs no code. This repo carries the pieces for both ways the site can be built.

## Option A: the website is the Next.js app (mysamriddhi.com)

Copy two files from this repo into the website repo:

| From this repo | To the website repo |
|---|---|
| `deploy/website/app/api/alpha-titans/vm/route.ts` | `app/api/alpha-titans/vm/route.ts` |
| `deploy/website/components/useVideoEngine.ts` | `components/useVideoEngine.ts` |

Then:

1. `npm i @google-cloud/compute`.
2. In `route.ts`, replace `signedIn()` with the site's own session check (the one behind `/api/auth/get-session`), so only signed-in users can start the VM.
3. In the `/alpha-titans` page:

   ```tsx
   const engine = useVideoEngine();   // "starting" | "ready" | "error"
   {engine === "starting" && <p>Starting the video engine… (about 1–2 minutes)</p>}
   <button disabled={engine !== "ready"}>Build</button>
   ```

## Option B: the site serves this repo's own server

`server/vm_trigger.py` adds `GET /api/vm` and `POST /api/vm/start`. `frontend/vm_start.js` calls the start route when the page loads and shows "Starting the video engine…" until the VM is RUNNING.

The routes are off by default. Switch them on only on the always-on web server, never on the VM:

```
AT_VM_TRIGGER=on
AT_VM_PROJECT=samriddhi-production
AT_VM_ZONE=asia-south1-c
AT_VM_NAME=myyukti
```

With the trigger off, `/api/vm/start` answers 404 and the page does nothing extra.

## One permission (both options)

The service account the website runs as needs only two permissions, on this one VM:

- `compute.instances.get`
- `compute.instances.start`

Either use a custom role with just those two, or use `roles/compute.instanceAdmin.v1` scoped to `myyukti`:

```bash
gcloud compute instances add-iam-policy-binding myyukti \
  --zone=asia-south1-c --project=samriddhi-production \
  --member="serviceAccount:<website-service-account>" \
  --role="roles/compute.instanceAdmin.v1"
```

## Cost note

Every page open starts the VM if it is stopped. It then stays up until 30 idle minutes after the last work. If that is too often, call the start only from the Build button, not on page open.
