"""Restore the twenty verified weight files from the RGBNT201 experiment archive."""
import argparse
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile


def restore(archive, root):
    entries = (root / "configs/RGBNT201/archive_weights.sha256").read_text(encoding="ascii").splitlines()
    with ZipFile(archive) as bundle:
        for line in entries:
            expected, name, location = line.split("  ")
            dest = root / location
            if dest.is_file():
                with dest.open("rb") as existing:
                    if hashlib.file_digest(existing, "sha256").hexdigest() == expected:
                        continue
                raise ValueError(f"Existing file differs from the archived version: {dest}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(name) as src, NamedTemporaryFile(dir=dest.parent, delete=False) as out:
                staged = Path(out.name)
                try:
                    digest = hashlib.sha256()
                    while chunk := src.read(1024 * 1024):
                        digest.update(chunk)
                        out.write(chunk)
                    if digest.hexdigest() != expected:
                        raise ValueError(f"Archive checksum mismatch: {name}")
                    out.close()
                    os.replace(staged, dest)
                finally:
                    out.close()
                    staged.unlink(missing_ok=True)
    print(f"Verified {len(entries)} weight files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    restore(parser.parse_args().archive, Path(__file__).resolve().parents[1])
