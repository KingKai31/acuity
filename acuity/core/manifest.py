"""manifest.jsonl and MANIFEST_SHA256 (CONTRACTS C8)."""

from pathlib import Path

from acuity.core.errors import ManifestError
from acuity.core.io import dumps_jsonl, sha256_hex, write_bytes

MANIFEST = "manifest.jsonl"
DIGEST = "MANIFEST_SHA256"


def _listed_files(run_dir: Path) -> list[str]:
    """Relative POSIX paths covered by the manifest; logs and reports are not covered."""
    paths = [p for p in (run_dir / "tasks").rglob("*") if p.is_file()]
    paths += [run_dir / n for n in ("run.json", "rejected.jsonl") if (run_dir / n).is_file()]
    return sorted(p.relative_to(run_dir).as_posix() for p in paths)


def _manifest_bytes(run_dir: Path) -> bytes:
    return dumps_jsonl(
        [
            {"path": rel, "sha256": sha256_hex((run_dir / rel).read_bytes())}
            for rel in _listed_files(run_dir)
        ]
    )


def write_manifest(run_dir: Path) -> str:
    data = _manifest_bytes(run_dir)
    digest = sha256_hex(data)
    write_bytes(run_dir / MANIFEST, data)
    write_bytes(run_dir / DIGEST, (digest + "\n").encode())
    return digest


def verify_manifest(run_dir: Path) -> str:
    try:
        recorded = (run_dir / MANIFEST).read_bytes()
        digest = (run_dir / DIGEST).read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ManifestError(f"missing manifest in {run_dir}: {exc}") from exc
    if sha256_hex(recorded) != digest:
        raise ManifestError(f"{DIGEST} does not match {MANIFEST}")
    if _manifest_bytes(run_dir) != recorded:
        raise ManifestError("files differ from manifest.jsonl (changed, missing or extra)")
    return digest
