"""Download benchmark traces and workload corpora from Hugging Face (VANT-Bench/vant-bench)."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_HF_REPO_ID = "VANT-Bench/vant-bench"
HF_DATASET_ENV = "VANT_BENCH_HF_DATASET"
HF_REPO_ID = os.environ.get(HF_DATASET_ENV, "").strip() or DEFAULT_HF_REPO_ID
HF_BASE_URL = f"https://huggingface.co/datasets/{HF_REPO_ID}/resolve/main"
TRACE_ARCHIVE_NAME = "vant-bench-traces-v1.0.tar.gz"
TRACE_ARCHIVE_SHA256 = "65120a989f92bc2f1e207c52603269febdf998e5e4857443936b56914d2126d7"
WORKLOAD_FILES = (
    "workloads/expected_calls.json",
    "workloads/tool_schemas.json",
    "workloads/multiturn_corpus.json",
    "workloads/interruption_corpus.json",
)


def _hf_repo_id() -> str:
    """Resolve the Hugging Face dataset repo ID, honoring ``VANT_BENCH_HF_DATASET``."""
    return os.environ.get(HF_DATASET_ENV, "").strip() or HF_REPO_ID


def _hf_base_url(repo_id: str | None = None) -> str:
    target = repo_id or _hf_repo_id()
    return f"https://huggingface.co/datasets/{target}/resolve/main"


class DownloadError(RuntimeError):
    """Raised when downloading benchmark assets from Hugging Face fails."""


def resolve_hf_token(token: str | None = None) -> str | None:
    """Resolve a Hugging Face token from explicit arg, env vars, or local HF cache.

    Passing ``token=""`` explicitly disables environment and cache fallback (anonymous request).
    """
    if token is not None:
        return token.strip() or None

    for env_var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = os.environ.get(env_var, "").strip()
        if value:
            return value

    hf_home = os.environ.get("HF_HOME", "").strip()
    candidates = [Path(hf_home) / "token"] if hf_home else []
    candidates.append(Path.home() / ".cache" / "huggingface" / "token")
    for path in candidates:
        try:
            if path.is_file():
                cached = path.read_text(encoding="utf-8").strip()
                if cached:
                    return cached
        except OSError:
            continue
    return None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _format_http_error(code: int, reason: str, remote_path: str, repo_id: str | None = None) -> str:
    target = repo_id or _hf_repo_id()
    if code in (401, 403):
        return (
            f"Download failed (HTTP {code} {reason} for {target}): "
            "set HF_TOKEN, pass --token, or run 'hf auth login' if the dataset is currently private."
        )
    return f"Download failed (HTTP {code} {reason} for {target}/{remote_path})."


def _download_via_urllib(remote_path: str, dest: Path, resolved_token: str | None) -> Path:
    repo_id = _hf_repo_id()
    url = f"{_hf_base_url(repo_id)}/{remote_path}"
    req = urllib.request.Request(url, headers={"User-Agent": "vant-bench"})
    if resolved_token:
        req.add_header("Authorization", f"Bearer {resolved_token}")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
    except urllib.error.HTTPError as exc:
        dest.unlink(missing_ok=True)
        raise DownloadError(_format_http_error(exc.code, str(exc.reason or "Error"), remote_path, repo_id)) from None
    except urllib.error.URLError as exc:
        dest.unlink(missing_ok=True)
        raise DownloadError(f"Download failed for {repo_id}/{remote_path}: {exc.reason}") from None
    return dest


def _download_file(remote_path: str, dest: Path, token: str | None = None) -> Path:
    repo_id = _hf_repo_id()
    dest.parent.mkdir(parents=True, exist_ok=True)
    resolved_token = resolve_hf_token(token)
    if importlib.util.find_spec("huggingface_hub") is not None:
        from huggingface_hub import hf_hub_download

        local_dir = dest.parent if "/" not in remote_path else dest.parents[remote_path.count("/")]
        hf_token: str | bool = resolved_token if resolved_token is not None else False
        try:
            cached = hf_hub_download(
                repo_id=repo_id,
                repo_type="dataset",
                filename=remote_path,
                local_dir=str(local_dir),
                token=hf_token,
            )
            return Path(cached)
        except Exception as exc:  # noqa: BLE001
            resp = getattr(exc, "response", None)
            code = getattr(resp, "status_code", None)
            if isinstance(code, int):
                reason = getattr(resp, "reason", "Error") or "Error"
                raise DownloadError(_format_http_error(code, str(reason), remote_path, repo_id)) from None
            raise DownloadError(f"Download failed for {repo_id}/{remote_path}: {exc}") from None

    return _download_via_urllib(remote_path, dest, resolved_token)


def download_dataset(
    out_dir: Path,
    *,
    what: str = "all",
    extract: bool = True,
    token: str | None = None,
) -> dict:
    """Download trace archive and/or workload JSONs from ``VANT-Bench/vant-bench``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[str] = []
    extracted_dir: Path | None = None

    if what in ("workloads", "all"):
        for rel in WORKLOAD_FILES:
            dest = out_dir / rel
            _download_file(rel, dest, token=token)
            downloaded.append(str(dest))

    if what in ("traces", "all"):
        archive = out_dir / TRACE_ARCHIVE_NAME
        if not archive.is_file() or _sha256(archive) != TRACE_ARCHIVE_SHA256:
            _download_file(TRACE_ARCHIVE_NAME, archive, token=token)
        digest = _sha256(archive)
        if digest != TRACE_ARCHIVE_SHA256:
            raise DownloadError(
                f"SHA-256 mismatch for {archive.name}: got {digest}, expected {TRACE_ARCHIVE_SHA256}"
            )
        downloaded.append(str(archive))
        if extract:
            extracted_dir = out_dir / "vant-bench-traces-v1.0"
            if not (extracted_dir / "MANIFEST.json").is_file():
                with tarfile.open(archive, "r:gz") as tf:
                    tf.extractall(out_dir)

    return {
        "repo_id": _hf_repo_id(),
        "out_dir": str(out_dir),
        "downloaded": downloaded,
        "traces_dir": str(extracted_dir) if extracted_dir else None,
        "trace_archive_sha256": TRACE_ARCHIVE_SHA256 if what in ("traces", "all") else None,
    }
