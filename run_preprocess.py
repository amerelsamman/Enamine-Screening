import argparse
import sys
import subprocess
from pathlib import Path
from src.config_utils import load_config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config_preprocess.yaml")
    p.add_argument("--skip-embed", action="store_true", help="Only run standardization, skip embedding step")
    args = p.parse_args()

    cfg = load_config(args.config)

    # run standardization (project-local copy)
    std_script = Path("src/preprocess/standardize_smiles.py")
    if not std_script.exists():
        raise FileNotFoundError(f"Standardize script not found: {std_script}")

    print(f"Running standardization with config {args.config}")
    # show progress every 10,000 standardized SMILES
    ret = subprocess.run([sys.executable, str(std_script), "--config", args.config, "--progress-every", "10000"])
    if ret.returncode != 0:
        raise RuntimeError("Standardization step failed")

    if args.skip_embed:
        print("Skipping embedding as requested")
        return

    emb_script = Path("src/preprocess/extract_transformer_embeddings.py")
    if not emb_script.exists():
        raise FileNotFoundError(f"Embedding script not found: {emb_script}")

    print(f"Running embedding with config {args.config}")
    # pass progress flag to show progress every 10,000 molecules
    ret = subprocess.run([sys.executable, str(emb_script), "--config", args.config, "--progress-every", "10000"])
    if ret.returncode != 0:
        raise RuntimeError("Embedding step failed")

    print("Preprocessing and embedding completed")


if __name__ == "__main__":
    main()
