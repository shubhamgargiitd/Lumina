"""Build a Windows release ZIP from tracked runtime sources and the compiled shell."""
from hashlib import file_digest
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
NAME = "Lumina-Windows-x64"
FIXED = {
    "README.md", "Setup.cmd", "docs/DESKTOP.md", "docs/BENCHMARKS.md",
    "backend/uv.lock", "backend/pyproject.toml", "backend/config.yaml",
    "scripts/setup.ps1", "scripts/setup_models.py", "scripts/verify_startup.py",
    "scripts/open_model_catalog.ps1",
}
MODULES = {"backend", "backend/pipelines", "backend/routes", "backend/services", "lumina_grouping"}


def main():
    tracked = set(subprocess.check_output(
        ["git", "ls-files", "-z"], cwd=ROOT
    ).decode().split("\0"))
    if FIXED - tracked:
        raise ValueError(f"Untracked release files: {FIXED - tracked}")
    modules = {name for name in tracked if name.endswith(".py") and name.rpartition("/")[0] in MODULES}
    dest = ROOT / "release-archive"
    dest.mkdir(exist_ok=True)
    path = dest / f"{NAME}.zip"
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        for name in sorted(FIXED | modules | {"Lumina.exe"}):
            if name == "Setup.cmd":
                archive.writestr(f"{NAME}/{name}", (ROOT / name).read_text(encoding="ascii").replace("\n", "\r\n"))
            else:
                archive.write(ROOT / name, f"{NAME}/{name}")
        archive.writestr(f"{NAME}/START HERE.txt", (
            "Lumina Photo Gallery for Windows x64\r\n\r\n"
            "1. Extract the entire ZIP to a short, writable path. Keep all files together.\r\n"
            "2. Run Setup.cmd once with internet access (several GB). Allow 15 GB free.\r\n"
            "3. Open Lumina.exe and choose Add Folder. Try a small folder first.\r\n\r\n"
            "Keep data/ private. Back it up before upgrading or removing the app.\r\n"
            "People is optional. See README.md for model terms and troubleshooting.\r\n"
            "https://github.com/shubhamgargiitd/Lumina#readme\r\n"
        ))
    with ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError("Corrupt ZIP")
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    (dest / "SHA256SUMS.txt").write_text(f"{digest}  {path.name}\n", encoding="ascii")
    print(path, path.stat().st_size, digest)


if __name__ == "__main__":
    main()
