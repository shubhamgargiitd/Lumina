import { useCallback, useEffect, useRef, useState } from "react";
import { changeAlbumPhotos, changeFavorites, createAlbum, deleteAlbum, fetchLibrary, renameAlbum } from "../api/client";
import type { Album, Library } from "../api/types";
import { photoCount } from "../components/libraryUtils";

type Target = "favorites" | Album;
interface Undo {
  target: Target;
  ids: number[];
  present: boolean;
}
export type LibraryNotice = { message: string; undo?: Undo; error?: boolean };
export type AlbumDialogState =
  | { action: "create" | "add"; ids: number[]; onDone?: () => void }
  | { action: "rename" | "delete"; album: Album };

export function useLibrary(baseUrl: string | null, enabled: boolean, refreshKey: number,
  onChange: (target: Target) => void, onOpen: (albumId: number | null) => void) {
  const [library, setLibrary] = useState<Library>({ albums: [], favorite_count: 0 });
  const [overrides, setOverrides] = useState(new Map<number, boolean>());
  const [dialog, setDialog] = useState<AlbumDialogState | null>(null);
  const [notice, setNotice] = useState<LibraryNotice | null>(null);
  const [busy, setBusy] = useState(false);
  const [dialogError, setDialogError] = useState("");
  const lock = useRef(false);
  const request = useRef(0);
  const notifyError = useCallback((err: unknown) => setNotice({
    message: err instanceof Error ? err.message : "Could not update your library.", error: true,
  }), []);

  const reload = useCallback(async () => {
    if (!baseUrl || !enabled) return;
    const id = ++request.current;
    try {
      const data = await fetchLibrary(baseUrl);
      if (request.current === id) setLibrary(data);
    } catch (err) {
      if (request.current === id) notifyError(err);
    }
  }, [baseUrl, enabled, notifyError]);

  useEffect(() => { void reload(); }, [reload, refreshKey]);
  useEffect(() => {
    if (!notice) return;
    const timer = window.setTimeout(() => setNotice(null), notice.undo ? 7500 : 4500);
    return () => window.clearTimeout(timer);
  }, [notice]);

  function showDialog(state: AlbumDialogState | null) {
    setDialogError("");
    setDialog(state);
  }

  function membershipNotice(target: Target, changed: number[], present: boolean, undoing: boolean) {
    const favorites = target === "favorites";
    const name = favorites ? "Favorites" : `“${target.name}”`;
    if (!changed.length) {
      setNotice({ message: present ? `Already in ${name}` : `Already removed from ${name}` });
      return;
    }
    if (favorites) {
      setOverrides(prev => {
        const next = new Map(prev);
        for (const id of changed) next.set(id, present);
        return next;
      });
    }
    setNotice(undoing ? { message: "Change undone" } : {
      message: `${photoCount(changed.length)} ${present ? "added to" : "removed from"} ${name}`,
      undo: { target, ids: changed, present: !present },
    });
    onChange(target);
  }

  async function save(operation: () => Promise<void>, inDialog = false) {
    if (lock.current || !baseUrl) return false;
    lock.current = true;
    setBusy(true);
    setDialogError("");
    try {
      await operation();
      if (inDialog) showDialog(null);
      void reload();
      return true;
    } catch (err) {
      if (inDialog) setDialogError(err instanceof Error ? err.message : "Could not save album.");
      else notifyError(err);
      return false;
    } finally {
      lock.current = false;
      setBusy(false);
    }
  }

  function change(target: Target, ids: number[], present: boolean, undoing = false) {
    return save(async () => {
      const result = target === "favorites"
        ? await changeFavorites(baseUrl!, ids, present)
        : await changeAlbumPhotos(baseUrl!, target.id, ids, present);
      membershipNotice(target, result.changed_ids, present, undoing);
    });
  }

  function submit(name: string, destination?: Album) {
    if (!dialog) return;
    void save(async () => {
      if (dialog.action === "rename") {
        await renameAlbum(baseUrl!, dialog.album.id, name);
        setNotice({ message: "Album renamed" });
      } else if (dialog.action === "delete") {
        await deleteAlbum(baseUrl!, dialog.album.id);
        onOpen(null);
        setNotice({ message: "Album deleted. Your photos are still in the library." });
      } else if ("ids" in dialog) {
        if (destination) {
          const result = await changeAlbumPhotos(baseUrl!, destination.id, dialog.ids, true);
          membershipNotice(destination, result.changed_ids, true, false);
        } else {
          const result = await createAlbum(baseUrl!, name, dialog.ids);
          if (dialog.ids.length) {
            membershipNotice({ id: result.album_id, name, cover_photo_id: null, photo_count: dialog.ids.length },
              result.changed_ids, true, false);
          } else {
            onOpen(result.album_id);
            setNotice({ message: `Created “${name}”` });
          }
        }
        dialog.onDone?.();
      }
    }, true);
  }

  const undo = notice?.undo;
  return { library, overrides, dialog, showDialog, dialogError, busy, submit, change, notice, setNotice,
    undo: undo ? () => void change(undo.target, undo.ids, undo.present, true) : undefined };
}
