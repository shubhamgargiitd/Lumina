import { Layers, Sparkles, Tag } from "lucide-react";
import type { CategoriesResponse, CategorySummary, SceneCluster } from "../api/types";

interface CategoriesViewProps {
  baseUrl: string;
  categories: CategoriesResponse | null;
  loading: boolean;
  onSelectCategory: (cat: CategorySummary) => void;
  onSelectTheme: (theme: SceneCluster) => void;
}

export function CategoriesView({
  baseUrl,
  categories,
  loading,
  onSelectCategory,
  onSelectTheme,
}: CategoriesViewProps) {
  if (loading && !categories) {
    return (
      <div className="flex h-full items-center justify-center text-sm text-zinc-400">
        Loading scene categories and themes...
      </div>
    );
  }

  const zeroShot = categories?.zero_shot ?? [];
  const themes = categories?.themes ?? [];

  if (zeroShot.length === 0 && themes.length === 0) {
    return (
      <div className="flex h-full flex-col items-center justify-center px-6 text-center">
        <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-zinc-900 text-zinc-500 ring-1 ring-zinc-800">
          <Layers className="h-7 w-7" />
        </div>
        <h2 className="text-base font-medium text-zinc-200">
          No scene categories or themes yet
        </h2>
        <p className="mt-1 max-w-sm text-xs text-zinc-500">
          Add a folder of photos to classify scenes with CLIP zero-shot prompts and discover visual themes via HDBSCAN.
        </p>
      </div>
    );
  }

  return (
    <div className="h-full space-y-8 overflow-y-auto p-6">
      {zeroShot.length > 0 && (
        <section>
          <div className="mb-3 flex items-center gap-2">
            <Tag className="h-4 w-4 text-indigo-400" />
            <h2 className="text-sm font-semibold text-zinc-200">
              Smart Categories (Zero-Shot CLIP)
            </h2>
          </div>
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5">
            {zeroShot.map((cat) => (
              <button
                key={cat.name}
                type="button"
                onClick={() => onSelectCategory(cat)}
                className="group overflow-hidden rounded-2xl border border-zinc-800/80 bg-zinc-900/50 text-left transition hover:border-indigo-500/40 hover:bg-zinc-900 cursor-pointer"
              >
                <div className="relative aspect-[4/3] w-full overflow-hidden bg-zinc-800">
                  {cat.cover_thumbnail_url ? (
                    <img
                      src={`${baseUrl}${cat.cover_thumbnail_url}`}
                      alt={cat.name}
                      loading="lazy"
                      className="h-full w-full object-cover transition duration-300 group-hover:scale-105"
                    />
                  ) : (
                    <div className="flex h-full w-full items-center justify-center text-zinc-600">
                      <Tag className="h-7 w-7" />
                    </div>
                  )}
                  <div className="absolute inset-0 bg-gradient-to-t from-black/75 via-transparent to-transparent" />
                  <div className="absolute inset-x-3 bottom-2.5 flex items-end justify-between gap-2">
                    <span className="truncate text-xs font-semibold text-white">
                      {cat.name}
                    </span>
                    <span className="shrink-0 rounded-full bg-black/60 px-2 py-0.5 text-[10px] text-zinc-200 tabular-nums">
                      {cat.photo_count}
                    </span>
                  </div>
                </div>
              </button>
            ))}
          </div>
        </section>
      )}

      {themes.length > 0 && (
        <section>
          <div className="mb-3 flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-amber-400" />
            <h2 className="text-sm font-semibold text-zinc-200">
              Discovered Themes (Unsupervised HDBSCAN)
            </h2>
          </div>
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5">
            {themes.map((theme) => (
              <button
                key={theme.id}
                type="button"
                onClick={() => onSelectTheme(theme)}
                className="group overflow-hidden rounded-2xl border border-zinc-800/80 bg-zinc-900/50 text-left transition hover:border-amber-500/40 hover:bg-zinc-900 cursor-pointer"
              >
                <div className="relative aspect-[4/3] w-full overflow-hidden bg-zinc-800">
                  {theme.cover_thumbnail_url ? (
                    <img
                      src={`${baseUrl}${theme.cover_thumbnail_url}`}
                      alt={theme.label}
                      loading="lazy"
                      className="h-full w-full object-cover transition duration-300 group-hover:scale-105"
                    />
                  ) : (
                    <div className="flex h-full w-full items-center justify-center text-zinc-600">
                      <Sparkles className="h-7 w-7" />
                    </div>
                  )}
                  <div className="absolute inset-0 bg-gradient-to-t from-black/75 via-transparent to-transparent" />
                  <div className="absolute inset-x-3 bottom-2.5 flex items-end justify-between gap-2">
                    <span className="truncate text-xs font-semibold text-white">
                      {theme.label}
                    </span>
                    <span className="shrink-0 rounded-full bg-black/60 px-2 py-0.5 text-[10px] text-zinc-200 tabular-nums">
                      {theme.photo_count}
                    </span>
                  </div>
                </div>
              </button>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
