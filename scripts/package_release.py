#!/usr/bin/env python3
"""Verify and archive the source manifest without datasets or generated outputs."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile

from verify_source import ROOT, main as verify


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True,help='New .tar.gz destination')
    args=parser.parse_args()
    target=args.output.resolve()
    if not target.name.endswith('.tar.gz'):
        parser.error('--output must end in .tar.gz')
    if target.exists() or target.with_name(target.name+'.sha256').exists():
        parser.error('Output already exists; select a new destination')
    verify()
    manifest=json.loads((ROOT/'SOURCE_MANIFEST.json').read_text())
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('xb') as raw:
        with gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as compressed:
            with tarfile.open(fileobj=compressed,mode='w') as archive:
                for name in sorted([*manifest['files'],'SOURCE_MANIFEST.json']):
                    source=ROOT/name
                    data=source.read_bytes()
                    info=tarfile.TarInfo('ColonGraph/'+name)
                    info.size=len(data)
                    info.mode=0o755 if source.suffix=='.sh' else 0o644
                    info.mtime=0
                    archive.addfile(info,io.BytesIO(data))
    digest=hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_name(target.name+'.sha256').write_text(digest+'  '+target.name+'\n')
    print('Archive:',target)
    print('SHA256:',digest)


if __name__=='__main__':
    main()
