"""Common CLI, checkout and run logging for the four paper reproductions."""

import argparse
from dataclasses import dataclass
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import TextIO
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def download_checkpoint(destination, url, expected, local_path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if local_path:
        shutil.copyfile(local_path, destination)
    else:
        with urlopen(url, timeout=60) as response, destination.open("wb") as handle:
            shutil.copyfileobj(response, handle)
    actual = sha256(destination)
    if actual != expected:
        raise ValueError(f"Unexpected SHA-256 for {destination.name}: {actual}")
    return actual


def checkout_revision(source, commit, destination, log=None):
    subprocess.run(["git", "clone", "-q", "--no-checkout", source, str(destination)],
                   stdout=log, stderr=log, check=True)
    subprocess.run(["git", "checkout", "-q", "--detach", commit], cwd=destination,
                   stdout=log, stderr=log, check=True)


def package_versions():
    names = ("torch", "torchvision", "numpy", "pandas", "scipy", "matplotlib",
             "seaborn", "gluonts", "mxnet", "pydantic", "scikit-learn", "torchdiffeq",
             "POT", "PyYAML", "tqdm")
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return versions


@dataclass
class PaperRun:
    repo: Path
    output: Path
    log: TextIO
    seed: int
    timeout: int
    env: dict[str, str]
    checkpoint: Path | None

    def python(self, *command, cwd=None):
        print("python", *command, file=self.log, flush=True)
        subprocess.run([sys.executable, *command], cwd=cwd or self.repo, env=self.env,
                       stdout=self.log, stderr=self.log, check=True, timeout=self.timeout)

    def seeded_python(self, script, *command, cwd=None, disable_onnx=False):
        disable = 'sys.modules["onnx"] = None\n' if disable_onnx else ""
        entry_point = (
            "import runpy, sys\nimport numpy as np\nimport torch\n"
            f"{disable}np.random.seed({self.seed})\ntorch.manual_seed({self.seed})\n"
            f'runpy.run_path("{script}", run_name="__main__")'
        )
        self.python("-c", entry_point, *command, cwd=cwd)

    def log_text(self):
        return (self.output / "run.log").read_text()


def run_paper(paper, description, source, commit, evaluate, *, external_checkpoint=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=ROOT / paper / "results",
                        help="Directory where seed-specific results will be stored")
    parser.add_argument("--source", help="Existing local clone or Git URL containing the pinned commit")
    if external_checkpoint:
        parser.add_argument("--checkpoint", type=Path, help="Use a local copy of the official download")
    parser.add_argument("--timeout", type=int, default=900, help="Seconds allowed for each Python subprocess")
    args = parser.parse_args()

    output = args.output.resolve() / f"seed-{args.seed}"
    output.mkdir(parents=True, exist_ok=True)
    record_path = output / "run.json"
    if record_path.exists():
        raise FileExistsError(f"Result already exists: {output}. Use another --output path.")
    env = {
        **os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MPLBACKEND": "Agg",
        "PYTHONHASHSEED": str(args.seed), "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
    }

    began = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"{paper}-") as temp, (output / "run.log").open("w") as log:
        repo = Path(temp) / "repo"
        checkout_revision(args.source or source, commit, repo, log)
        run = PaperRun(repo, output, log, args.seed, args.timeout, env, getattr(args, "checkpoint", None))
        scores, hashes = evaluate(run)

    record = {
        "paper": paper, "repository": source, "commit": commit, "python": sys.version.split()[0],
        "packages": package_versions(), "device": "cpu", "seed": args.seed, "sha256": hashes,
        "elapsed_seconds": round(time.monotonic() - began, 2), "metrics": scores,
    }
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))
