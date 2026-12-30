from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
lines=(root/'SHA256SUMS.txt').read_text().splitlines()
for line in lines:
    sha,name=line.split("  ",1)
    p=(root/name).resolve()
    if not p.is_relative_to(root) or not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=sha:
        raise SystemExit("Check failed for "+name)
print("Verified",len(lines),"files")
