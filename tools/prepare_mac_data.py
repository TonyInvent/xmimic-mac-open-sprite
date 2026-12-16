"""Copy only the verified XMimic files from an existing MacMimic data directory."""

import argparse
import hashlib
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?", default=Path.home() / "mac_mimic/data")
    args = parser.parse_args()
    entries = (ROOT / "tools/data_sha256.txt").read_text().splitlines()
    for line in entries:
        digest, name = line.split(maxsplit=1)
        dest = ROOT / name
        directory = "lafan1_g1" if dest.suffix == ".csv" else "g1_description/meshes"
        source = dest if dest.exists() else args.data / directory / dest.name
        if not source.is_file():
            raise FileNotFoundError(f"{source} missing. For a fresh download run bash tools/download_data.sh")
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected SHA-256 for {source}. Refusing to overwrite or import it.")
        if dest != source:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
    print(f"Verified {len(entries)} XMimic files")


if __name__ == "__main__":
    main()
