"""Wait for the already registered finite queue, audit once, and package results."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--group',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--masks',type=Path,required=True)
    p.add_argument('--queue-pid',type=int,required=True);a=p.parse_args()
    while True:
        status_path=a.group/'group_status.json'
        status=json.loads(status_path.read_text()) if status_path.exists() else {}
        if status.get('status')=='failed':raise RuntimeError('Registered modelling queue failed; no automatic retry')
        if status.get('status')=='modelling_completed':break
        assert Path(f'/proc/{a.queue_pid}').exists(),'Queue exited without completion'
        time.sleep(10)
    out=a.group/'independent_analysis'
    command=[sys.executable,'-B','-u',str(Path(__file__).with_name('finalize.py')),
             '--group',str(a.group),'--source',str(a.source),'--masks',str(a.masks),'--out',str(out)]
    with (a.group/'independent_analysis.log').open('x') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    audit=json.loads((out/'final_audit.json').read_text());assert audit['status']=='passed'
    files=[x for x in a.group.rglob('*') if x.is_file() and x.name not in ['final_artifacts.zip','delivery.json','artifact_manifest.json']]
    # Include the complete scientific sources and the separate CPU analysis.
    sources=[]
    for root,label in [(a.source,'source_snapshot'),(Path(__file__).parent,'analysis_source')]:
        for f in sorted(root.rglob('*')):
            if f.is_file() and '__pycache__' not in f.parts:sources.append((f,f'{label}/{f.relative_to(root).as_posix()}'))
    entries=[(f,f.relative_to(a.group).as_posix()) for f in sorted(files)]+sources
    for relative in ['extraction/patch_features.csv','extraction/quality_description.csv','extraction/status.json',
                     'extraction_registration.json','extraction_launcher.json','modelling_registration.json',
                     'group_status.json','frozen_features.py.log','modelling_v002_preflight_tests.log']:
        f=a.group.parent/relative
        if f.is_file():entries.append((f,'phase1_and_preserved_failure/'+relative))
    for relative in ['audit.json','mask_links.json']:
        f=a.masks/relative
        entries.append((f,'input_mask_provenance/'+relative))
    manifest={name:{'sha256':sha(f),'bytes':f.stat().st_size} for f,name in entries}
    (a.group/'artifact_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    archive=a.group/'final_artifacts.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f,name in entries:z.write(f,name)
        z.write(a.group/'artifact_manifest.json','artifact_manifest.json')
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        assert sum(n.endswith('model.joblib') for n in z.namelist())==60
    receipt={'status':'completed','archive_sha256':sha(archive),'archive_bytes':archive.stat().st_size,
             'manifest_files':len(manifest),'new_regression_models':60,'frozen_encoder_sources':15,
             'holdout_images_read':False,'new_neural_training':False}
    (a.group/'delivery.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':main()
