import { useEffect, useState } from "react";
import { ChevronLeft, ChevronRight, Sparkles } from "lucide-react";
import { dismissPersonSuggestion, fetchReviewPairs, rejectPersonSuggestion } from "../api/client";
import type { PersonCluster, ReviewPairs } from "../api/types";

type Props = {
  baseUrl: string;
  minimum: number;
  people: PersonCluster[];
  version?: number;
  refreshKey: number;
  review: (target: number, candidate: number) => void;
  refresh: () => void;
};

export function PeopleSuggestions({ baseUrl, minimum, people, version, refreshKey, review, refresh }: Props) {
  const [result, setResult] = useState<ReviewPairs>();
  const [index, setIndex] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    setError("");
    setResult(undefined);
    setIndex(0);
    fetchReviewPairs(baseUrl, minimum, controller.signal).then(data => {
      if (controller.signal.aborted) return;
      if (data.membership_version !== version) setError("People have changed. Refresh to review new matches.");
      else setResult(data);
    }).catch(() => {
      if (!controller.signal.aborted) setError("Couldn’t load suggested matches.");
    });
    return () => controller.abort();
  }, [baseUrl, minimum, version, refreshKey, retry]);

  if (error) return (
    <div role="alert" className="mb-4 text-xs text-amber-200">
      {error} <button className="ml-2 underline" onClick={() => { setRetry(n => n + 1); refresh(); }}>Refresh</button>
    </div>
  );
  if (!result) return <p role="status" className="mb-4 text-xs text-zinc-400">Checking for matching faces…</p>;
  const pair = result.items[index];
  if (!pair || result.membership_version !== version) return null;
  const target = people.find(p => p.id === pair.target_id);
  const candidate = people.find(p => p.id === pair.candidate_id);
  if (!target || !candidate || (!target.is_user_named && target.photo_count < minimum)) return null;

  async function decide(separate: boolean) {
    setBusy(true);
    try {
      const save = separate ? rejectPersonSuggestion : dismissPersonSuggestion;
      await save(baseUrl, pair.target_id, pair.candidate_id, version);
      setResult(prev => prev && ({ ...prev, items: prev.items.filter(item => item !== pair) }));
      setIndex(0);
      refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Couldn’t save your decision.");
    } finally {
      setBusy(false);
    }
  }

  const button = "rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-2 text-xs font-medium text-zinc-200 hover:bg-zinc-800 disabled:opacity-50";
  return (
    <section aria-label="Suggested matches" className="mb-5 rounded-2xl border border-indigo-400/25 bg-indigo-500/5 p-4">
      <div className="mb-3 flex items-center justify-between gap-2">
        <h2 className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
          <Sparkles className="h-4 w-4 text-indigo-300" /> Are these the same person?
        </h2>
        {result.items.length > 1 && (
          <div className="flex items-center gap-2 text-xs text-zinc-300">
            <button aria-label="Previous suggestion" disabled={busy || index === 0} className="p-1 disabled:opacity-30" onClick={() => setIndex(index - 1)}><ChevronLeft size={16} /></button>
            {index + 1} of {result.items.length}
            <button aria-label="Next suggestion" disabled={busy || index + 1 === result.items.length} className="p-1 disabled:opacity-30" onClick={() => setIndex(index + 1)}><ChevronRight size={16} /></button>
          </div>
        )}
      </div>
      <div className="flex flex-wrap items-center gap-x-7 gap-y-4">
        {[target, candidate].map((person, i) => (
          <div key={person.id} className="flex min-w-0 items-center gap-3">
            <img className="h-20 w-20 rounded-xl bg-zinc-800 object-cover" alt={person.name}
              src={baseUrl + (i ? pair.candidate_face : pair.target_face) + "?v=" + version} />
            <div className="min-w-0">
              <div className="max-w-36 truncate text-sm font-medium text-zinc-100" title={person.name}>{person.name}</div>
              <div className="text-xs text-zinc-400">{person.photo_count} photos</div>
            </div>
          </div>
        ))}
        <div className="ml-auto flex flex-wrap items-center gap-2">
          <button disabled={busy} className="rounded-lg bg-indigo-600 px-3 py-2 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
            onClick={() => review(target.id, candidate.id)}>Review merge</button>
          <button disabled={busy} className={button} onClick={() => void decide(true)}>Different people</button>
          <button disabled={busy} className={button} onClick={() => void decide(false)}>Later</button>
        </div>
      </div>
    </section>
  );
}
