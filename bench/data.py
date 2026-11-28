"""Pinned downloads: Hub dataset files by revision, plain URLs checked against a sha256."""

from pathlib import Path

from bench import config, store

CACHE = config.ROOT / "data" / "cache"


def hub_file(repo, filename, revision):
    from huggingface_hub import hf_hub_download
    path = Path(hf_hub_download(repo, filename, repo_type="dataset", revision=revision))
    return path, dict(repo=repo, file=filename, revision=revision, sha256=store.sha256_file(path))


def url_file(url, sha256, name):
    import httpx
    path = CACHE / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        resp = httpx.get(url, follow_redirects=True, timeout=60)
        resp.raise_for_status()
        path.write_bytes(resp.content)
    got = store.sha256_file(path)
    if sha256 and got != sha256:
        raise ValueError(f"{name}: sha256 {got} != pinned {sha256}")
    return path, dict(url=url, sha256=got)
