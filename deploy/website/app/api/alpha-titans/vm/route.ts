// Start the build VM from the website (Next.js App Router).
// Copy to: app/api/alpha-titans/vm/route.ts in the website repo.
//   GET  -> { vm, status }               RUNNING, TERMINATED, STAGING, ...
//   POST -> starts the VM if it is stopped; a no-op when it is up or booting.
// The VM's own cron (@reboot) runs the agent pipeline once it boots, and the
// owner's idle script stops it 30 minutes after the work ends.
// Needs: npm i @google-cloud/compute, and the site's service account with
// compute.instances.get + compute.instances.start on the VM.
import { InstancesClient } from "@google-cloud/compute";

const VM = {
  project: process.env.AT_VM_PROJECT ?? "samriddhi-production",
  zone: process.env.AT_VM_ZONE ?? "asia-south1-c",
  instance: process.env.AT_VM_NAME ?? "myyukti",
};
const STOPPED = ["TERMINATED", "STOPPED", "SUSPENDED"];
const compute = new InstancesClient();

// Replace with the site's own session check (the one behind
// /api/auth/get-session) so only signed-in users can start the VM.
async function signedIn(_req: Request): Promise<boolean> {
  return true;
}

export async function GET(req: Request) {
  if (!(await signedIn(req))) return new Response("unauthorized", { status: 401 });
  const [vm] = await compute.get(VM);
  return Response.json({ vm: VM.instance, status: vm.status });
}

export async function POST(req: Request) {
  if (!(await signedIn(req))) return new Response("unauthorized", { status: 401 });
  const [vm] = await compute.get(VM);
  const was = vm.status ?? "UNKNOWN";
  if (STOPPED.includes(was)) {
    await compute.start(VM);
    return Response.json({ vm: VM.instance, status: "STARTING", was });
  }
  return Response.json({ vm: VM.instance, status: was, was });
}
