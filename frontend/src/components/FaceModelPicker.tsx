import type { FaceModel, SettingsPayload } from "../api/types";

export function FaceModelPicker({ settings, saving, onChange }: {
  settings: SettingsPayload;
  saving: boolean;
  onChange: (value: FaceModel) => void;
}) {
  const options = settings.face_model_options;
  if (!options) return null;
  const model = settings.faces.model_name;
  if (!options.installed.length) return <section className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-3.5">
    <h3 className="text-sm">People is off</h3>
    <p className="mt-2 text-xs leading-relaxed text-zinc-400">
      Face recognition needs an optional InsightFace model. See the desktop guide for model terms
      and setup. After installing the model, reopen Lumina and rescan your folders.
    </p>
  </section>;
  return <section className="rounded-xl border border-zinc-800/80 bg-zinc-900/50 p-3.5">
    <label className="flex items-center justify-between gap-3 text-sm">
      Face recognition model
      <select className="rounded-lg border border-zinc-700 bg-zinc-950 px-2 py-1.5 disabled:text-zinc-400"
        value={model} disabled={saving || options.locked} aria-describedby="model-help"
        onChange={e => onChange(e.target.value as FaceModel)}>
        <option value="buffalo_s" disabled={!options.installed.includes("buffalo_s")}>buffalo_s (compact)</option>
        <option value="buffalo_l" disabled={!options.installed.includes("buffalo_l")}>buffalo_l (large)</option>
      </select>
    </label>
    <p id="model-help" className="mt-2 text-xs leading-relaxed text-zinc-400">
      {options.locked
        ? "To preserve People edits, choose a different model in a new catalog before adding folders."
        : "Save your choice before adding folders. The larger model needs more memory and processing time."}
      {!options.installed.includes("buffalo_l") && " The large model is not installed."}
    </p>
  </section>;
}
