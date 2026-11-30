"""Assemble a self-contained Hugging Face Space folder (hf_space/) and optionally upload it.

The Space only SERVES predictions: it ships the trained model and the small data
tables the app reads (~8 MB), not the 1.75 GB raw CSV.

Usage
  python deploy/build_space.py                                  # build hf_space/ only
  python deploy/build_space.py --upload --repo-id USER/NAME     # build + create/update Space
  python deploy/build_space.py --upload --repo-id USER/NAME --private
  python deploy/build_space.py --upload --repo-id USER/NAME --mode gradio   # existing Gradio Space, no PRO
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "hf_space"

FILES = {
    # serving code
    "src/__init__.py": "src/__init__.py",
    "src/config.py": "src/config.py",
    "src/features.py": "src/features.py",
    "src/weather.py": "src/weather.py",
    "src/predict.py": "src/predict.py",
    "api/__init__.py": "api/__init__.py",
    "api/main.py": "api/main.py",
    "api/static/index.html": "api/static/index.html",
    "api/static/styles.css": "api/static/styles.css",
    "api/static/app.js": "api/static/app.js",
    # model + data the Predictor loads
    "models/model.joblib": "models/model.joblib",
    "data/processed/station_day.parquet": "data/processed/station_day.parquet",
    "data/processed/stations.parquet": "data/processed/stations.parquet",
    "data/external/rainfall.parquet": "data/external/rainfall.parquet",
    "data/external/station_cells.parquet": "data/external/station_cells.parquet",
}
MODE_FILES = {
    # Docker Space (needs HF PRO on free hardware)
    "docker": {
        "deploy/Dockerfile": "Dockerfile",
        "deploy/requirements.txt": "requirements.txt",
        "deploy/SPACE_README.md": "README.md",
    },
    # Gradio-SDK Space: app.py starts the FastAPI app on port 7860
    "gradio": {
        "deploy/gradio_app.py": "app.py",
        "deploy/requirements-gradio.txt": "requirements.txt",
        "deploy/packages.txt": "packages.txt",
        "deploy/SPACE_README_gradio.md": "README.md",
    },
}


def build(mode: str = "gradio") -> None:
    # empty the folder's contents (not the folder itself: on Windows it may be
    # held open by another process, which made rmtree fail half-way)
    OUT.mkdir(exist_ok=True)
    for p in OUT.iterdir():
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    total = 0
    for src, dst in {**FILES, **MODE_FILES[mode]}.items():
        s, d = ROOT / src, OUT / dst
        if not s.exists():
            raise SystemExit(f"Missing {src}: run the pipeline first (see README).")
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s, d)
        total += s.stat().st_size
    print(f"Built {OUT} ({mode} mode, {total / 1e6:.1f} MB)")


def check_build(mode: str) -> set[str]:
    """Refuse to upload an incomplete folder (e.g. after a failed rebuild)."""
    expected = set(FILES.values()) | set(MODE_FILES[mode].values())
    ours = {p.relative_to(OUT).as_posix() for p in OUT.rglob("*") if p.is_file()}
    missing = sorted(expected - ours)
    if missing:
        raise SystemExit(f"hf_space/ is incomplete, not uploading. Missing: {missing}")
    return ours


def upload(repo_id: str, private: bool, mode: str) -> None:
    from huggingface_hub import HfApi
    ours = check_build(mode)
    api = HfApi()
    if api.repo_exists(repo_id, repo_type="space"):
        # files in the Space that this upload doesn't replace get removed
        # (except .gitattributes); previous versions stay in the Space history
        stale = [f for f in api.list_repo_files(repo_id, repo_type="space")
                 if f not in ours and f != ".gitattributes"]
    else:
        api.create_repo(repo_id, repo_type="space", space_sdk=mode, private=private)
        stale = []
    if stale:
        print("Removing old files:", ", ".join(stale))
    api.upload_folder(folder_path=str(OUT), repo_id=repo_id, repo_type="space",
                      commit_message="Deploy beach bacteria risk app (FastAPI + map UI)",
                      delete_patterns=stale or None)
    print(f"Uploaded. Space: https://huggingface.co/spaces/{repo_id}")
    print(f"App URL (after build): https://{repo_id.replace('/', '-').lower()}.hf.space")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--repo-id", help="e.g. yourname/beach-bacteria-risk")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--mode", choices=["docker", "gradio"], default="gradio",
                    help="gradio (default): Gradio-SDK Space, works on free ZeroGPU; "
                         "docker: needs HF PRO for free cpu-basic hardware")
    a = ap.parse_args()
    build(a.mode)
    if a.upload:
        if not a.repo_id:
            raise SystemExit("--repo-id is required with --upload")
        upload(a.repo_id, a.private, a.mode)
