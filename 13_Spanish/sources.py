"""Read locally approved Spanish XML files, checking exact bytes before use."""
from pathlib import Path
import hashlib, urllib.request, argparse
from xml.etree import ElementTree

REPO = "YaxinCui/ABSADataset"
REF = "175bdc1ead020dae16e4e356c849901cedf4e3cf"
DIGESTS = {
    "train": "79ff31321d9277a77a735c84ce9e34d56e36e4e4338e294a58f536cc5a7c38f1",
    "test": "195e6d6a05e2702a13206a2f2e401a6981025f29e623fdda7a66c52f737ed263",
}

def url(split):
    return (f"https://raw.githubusercontent.com/{REPO}/{REF}/"
            f"SemEval2016Task5/{split}/restaurants_{split}_spanish.xml")

def filename(folder, split):
    return Path(folder) / f"es16{split}.xml"

def check(data, split):
    if hashlib.sha256(data).hexdigest() != DIGESTS[split]:
        raise ValueError(f"Unexpected {split} digest")
    if any(tag in data.upper() for tag in (b"<!DOCTYPE", b"<!ENTITY")):
        raise ValueError("DTD and entities rejected")
    return ElementTree.fromstring(data)

def read(folder, split):
    return check(filename(folder, split).read_bytes(), split)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--fetch-with-permission", action="store_true",
                        help="Use only if you have permission to retrieve and use this mirror")
    args = parser.parse_args()
    for split in DIGESTS:
        dest = filename(args.folder, split)
        if not dest.exists() and args.fetch_with_permission:
            with urllib.request.urlopen(url(split), timeout=60) as stream:
                data = stream.read(2_000_000)
            check(data, split)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as out:
                out.write(data)
        read(args.folder, split)
        print(dest.name, DIGESTS[split], "verified")

if __name__ == "__main__":
    main()
