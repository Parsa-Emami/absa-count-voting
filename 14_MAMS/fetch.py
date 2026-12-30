"""Verify or retrieve the approved original MAMS-ACSA XML release."""
from pathlib import Path
import hashlib,urllib.request,argparse
REV="cddcdb0f423b3fdb2c76b70744737abed3a00d17"
BASE="https://raw.githubusercontent.com/siat-nlp/MAMS-for-ABSA/"+REV+"/data/MAMS-ACSA/raw/"
DIGESTS={
 "train":"24c6a1a9f769ec5a9a1fc9a63077001339cec65317e3e72cf053d8055ec5f1ac",
 "val":"d4536b0ced8e77f53f88ff1835fcf561e0de02e41a509982f76eb9b8a375b2ed",
 "test":"cc0dc3c5b711653daa9ac886c6517d3ebf8752954b73715692d7765fec4a57f5"}
def verify(data,split):
    if hashlib.sha256(data).hexdigest()!=DIGESTS[split]:
        raise ValueError("Unexpected digest for "+split)
def read(folder,split):
    path=Path(folder)/(split+".xml")
    b=path.read_bytes()
    verify(b,split)
    if any(tag in b.upper() for tag in (b"<!DOCTYPE",b"<!ENTITY")):
        raise ValueError("DTD and entities rejected")
    from xml.etree.ElementTree import fromstring
    return fromstring(b)
if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("folder",type=Path)
    args.add_argument("--fetch-with-permission",action="store_true")
    a=args.parse_args()
    for split in DIGESTS:
        p=a.folder/(split+".xml")
        if a.fetch_with_permission and not p.exists():
            with urllib.request.urlopen(BASE+p.name,timeout=90) as stream:
                b=stream.read(2_000_000)
            verify(b,split)
            p.parent.mkdir(parents=True,exist_ok=True)
            with p.open("xb") as out:
                out.write(b)
        read(a.folder,split)
        print(p.name,DIGESTS[split],"verified")
