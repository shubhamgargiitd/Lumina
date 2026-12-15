import type { ProgressEventPayload } from "../api/types";

export function subscribeProgress(baseUrl: string, publish: (p: ProgressEventPayload) => void,
                                  onFinished: (jobId: string) => void) {
  let last = -Infinity;
  let timer: number | undefined;
  let latest: ProgressEventPayload;
  const source = new EventSource(baseUrl + "/events/progress");
  const flush = () => {
    window.clearTimeout(timer);
    timer = undefined;
    last = Date.now();
    publish(latest);
  };
  source.onmessage = ({data}) => {
    let event: ProgressEventPayload;
    try { event = JSON.parse(data); } catch { return; }
    if (!event || typeof event.state !== "string") return;
    latest = event;
    const delay = 350 - (Date.now() - last);
    if (event.state === "complete" || event.state === "error" || delay <= 0) flush();
    else if (timer === undefined) timer = window.setTimeout(flush, delay);
    if (event.state === "complete" && event.job_id) onFinished(event.job_id);
  };
  return () => { window.clearTimeout(timer); source.close(); };
}
