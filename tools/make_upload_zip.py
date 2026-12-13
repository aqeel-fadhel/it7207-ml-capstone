"""Build capstone_upload.zip for uploading to the SageMaker notebook instance.

Uses forward-slash paths (Windows' Compress-Archive does not) so `unzip` on
Linux recreates the folders correctly. Leaves out the virtualenv, caches, the
course brief, private AWS state, screenshots, the cloud export, the Moodle
submission folder and anything that looks like a credential or environment file.
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "capstone_upload.zip"
SKIP_DIRS = {
    ".venv", "venv", "__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".git",
    "private", "evidence", "cloud_export", ".aws", "submission",
}
SKIP_SUFFIXES = {".docx", ".zip", ".pem", ".key", ".env"}
SKIP_NAMES = {".env", "credentials", "aws_state.json"}


def skipped(rel: Path) -> bool:
    name = rel.name.lower()
    return (
        bool(SKIP_DIRS & set(rel.parts))
        or rel.suffix.lower() in SKIP_SUFFIXES
        or name in SKIP_NAMES
        or name.startswith("config.local.")
        or name.startswith(".env.")
    )


def main() -> None:
    count = 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(ROOT.rglob("*")):
            rel = path.relative_to(ROOT)
            if path.is_dir() or skipped(rel):
                continue
            zf.write(path, rel.as_posix())
            count += 1
    print(f"Wrote {OUT.name}: {count} files, {OUT.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
