import { useCallback, useState } from "react";
import { addFolder, deleteFolder, fetchFolders, pickFolderNative, rescanFolder } from "../api/client";
import type { FolderItem } from "../api/types";

export function useFolderActions(
  baseUrl: string | null, selectedId: number | undefined, navigate: (tab: "photos") => void,
  refreshAll: () => Promise<void>, setFolders: (items: FolderItem[]) => void,
  setToastError: (message: string) => void,
) {
  const [verifyFolder, setVerifyFolder] = useState<FolderItem | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [removeFolder, setRemoveFolder] = useState<FolderItem | null>(null);
  const [removing, setRemoving] = useState(false);

  const handleAddFolder = useCallback(async () => {
    if (!baseUrl) return;
    try {
      const picked = await pickFolderNative();
      if (!picked) return;
      await addFolder(baseUrl, picked, true);
      const fl = await fetchFolders(baseUrl);
      setFolders(fl);
    } catch (err) {
      setToastError(err instanceof Error ? err.message : "Failed to add folder");
    }
  }, [baseUrl, setFolders, setToastError]);

  const handleRescanFolder = useCallback(
    async (folderId: number, verify = false) => {
      if (!baseUrl) return;
      try {
        if (verify) setSubmitting(true);
        await rescanFolder(baseUrl, folderId, verify);
        if (verify) setVerifyFolder(null);
        const fl = await fetchFolders(baseUrl);
        setFolders(fl);
      } catch (err) {
        if (verify) setVerifyFolder(null);
        setToastError(err instanceof Error ? err.message : "Failed to rescan folder");
      } finally {
        if (verify) setSubmitting(false);
      }
    },
    [baseUrl, setFolders, setToastError]
  );

  const handleDeleteFolder = useCallback(
    async (folderId: number) => {
      if (!baseUrl) return;
      try {
        setRemoving(true);
        await deleteFolder(baseUrl, folderId);
        if (selectedId === folderId) navigate("photos");
        await refreshAll();
      } catch (err) {
        setToastError(err instanceof Error ? err.message : "Failed to remove folder");
      } finally {
        setRemoving(false);
        setRemoveFolder(null);
      }
    },
    [baseUrl, selectedId, refreshAll, navigate, setToastError]
  );

  return { handleAddFolder, handleRescanFolder, handleDeleteFolder, removeFolder, setRemoveFolder,
    removing, verifyFolder, setVerifyFolder, submitting };
}
