"""Optional audit of reported sentence-to-review identifiers against public XML mirrors."""
from pathlib import Path
from xml.etree import ElementTree
import csv,hashlib,json,argparse,sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fetch import obtain,check
FILES={
    'es':('spanish','195e6d6a05e2702a13206a2f2e401a6981025f29e623fdda7a66c52f737ed263'),
    'fr':('french','3a3b34382d092880beec95fa04e3fc95b7030d0b7d332fdc1df4641ca2665b89'),
    'nl':('dutch','81fac150fb633f8712fcce715eb48d593d270856b3b9e495d4c78e4c7a84d330'),
    'ru':('russian','985cc7edd43dd677183d527c3a372de470df5744b0b6afcfde8c1bda52a99e95')}
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--xml-dir',type=Path,help='Private directory with es16test.xml, fr16test.xml, nl16test.xml, ru16test.xml')
    args=parser.parse_args()
    rows=[]
    for ds,(lang,digest) in FILES.items():
        url='https://raw.githubusercontent.com/YaxinCui/ABSADataset/175bdc1ead020dae16e4e356c849901cedf4e3cf/SemEval2016Task5/test/restaurants_test_'+lang+'.xml'
        xml=(args.xml_dir/(ds+'16test.xml')).read_bytes() if args.xml_dir else obtain(url,3_000_000)
        check(hashlib.sha256(xml).hexdigest()==digest,'XML digest mismatch')
        check(b'<!DOCTYPE' not in xml.upper() and b'<!ENTITY' not in xml.upper(),'Unsupported XML syntax')
        root=ElementTree.fromstring(xml)
        items=[(s.get('id'),r.get('rid'),s.findtext('text')) for r in root.findall('Review') for s in r.findall('.//sentence') if s.findall('.//Opinion')]
        lookup={i:(r,t) for i,r,t in items}
        check(len(lookup)==len(items),'Duplicate XML identifiers')
        data=[json.loads(s) for s in (args.inputs/'cross/data/restaurant'/ds/'test.json').read_text(encoding='utf-8').splitlines()]
        check(len({x['id'] for x in data})==len(data),'Duplicate release identifiers')
        for row in data:
            check(lookup[row['id']]==(row['id'].rsplit(':',1)[0],row['text']),'Review ID or sentence mismatch')
        rows.append(dict(panel=ds,verified_rows=len(data),reviews=len({x['id'].rsplit(':',1)[0] for x in data}),
                    annotated_xml_rows=len(items),absent_from_release=len(items)-len(data),url=url,sha256=digest))
    with args.out.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
    print('Verified',sum(r['verified_rows'] for r in rows),'released sentence IDs, texts and mapped review IDs against XML.')
if __name__=='__main__':main()
