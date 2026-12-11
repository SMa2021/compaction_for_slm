"""Download only the labeled answerable train/dev members of the official archive."""

import argparse
from pathlib import Path, PurePosixPath
import zipfile

from .common import load_examples, sha256_file, write_json

DRIVE_ID = "1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h"
SOURCE = "https://github.com/StonyBrookNLP/musique/blob/main/download_data.sh"
FILES = ("musique_ans_v1.0_train.jsonl", "musique_ans_v1.0_dev.jsonl")


def prepare(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    archive = output / "musique_v1.0.zip"
    if not all((output / name).is_file() for name in FILES):
        if not archive.exists():
            import gdown
            partial = archive.with_suffix(".zip.partial")
            result = gdown.download(id=DRIVE_ID, output=str(partial), quiet=False)
            if result is None:
                raise RuntimeError("Official download failed; see README for manual download.")
            partial.replace(archive)
        with zipfile.ZipFile(archive) as zipped:
            for name in FILES:
                matches = [n for n in zipped.namelist() if PurePosixPath(n).name == name and not n.startswith("__MACOSX/")]
                if len(matches) != 1:
                    raise ValueError(f"Expected one archive member for {name}, got {matches}")
                # Write known basenames only; never extract arbitrary archive paths.
                (output / name).write_bytes(zipped.read(matches[0]))
    manifest = {"source": SOURCE, "google_drive_id": DRIVE_ID, "files": {}}
    if archive.exists():
        manifest["archive_sha256"] = sha256_file(archive)
    split_ids = []
    for name in FILES:
        path = output / name
        examples = load_examples(path)
        split_ids.append({e["id"] for e in examples})
        manifest["files"][name] = {"count": len(examples), "sha256": sha256_file(path)}
    if split_ids[0] & split_ids[1]:
        raise ValueError("Train/dev question IDs overlap")
    write_json(output / "manifest.json", manifest)
    print(manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/musique")
    prepare(parser.parse_args().output)


if __name__ == "__main__":
    main()
