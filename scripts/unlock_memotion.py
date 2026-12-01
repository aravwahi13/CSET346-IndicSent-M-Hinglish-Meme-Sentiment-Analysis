"""Extract password-protected Memotion label CSVs using a supplied authorised password."""

import argparse
import getpass
import zipfile
from pathlib import Path


def extract(zip_path, output, password):
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(output, pwd=password.encode())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/raw/memotion/Memotion 3")
    parser.add_argument("--output", default="data/raw/memotion/labels")
    args = parser.parse_args()
    root = Path(args.root)
    output = Path(args.output)
    password = getpass.getpass("Memotion 3 CSV password: ")
    try:
        for name in ["memotion3.zip", "memotion3-val.zip", "memotion3-test.zip"]:
            extract(root / name, output, password)
    except (RuntimeError, zipfile.BadZipFile) as error:
        raise SystemExit(f"Extraction failed. Check the password supplied by the dataset organisers. Details: {error}")
    print(f"Label CSVs extracted to {output}")


if __name__ == "__main__":
    main()
