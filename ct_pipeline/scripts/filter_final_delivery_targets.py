"""Keep only the user's final vertebra range in delivery; preserve other images locally."""
from collections import Counter
from pathlib import Path
import shutil
import sys
import uuid
from full_delivery_context import ROOT,read,batches

sys.path.insert(0,str(ROOT/'src'))
from ctpipeline.common import atomic_json,file_hash


def apply(previous_only=False):
    ledger=read(ROOT/'reports/scope_change_T6-T12/ledger.json')
    contexts=batches(require_finished=not previous_only)
    if previous_only:
        contexts=contexts[:1]
    delivery=Path(ledger['delivery_directory']).resolve()
    wanted=ledger['final_delivery_targets']
    moved=0
    for context in contexts:
        root=context['root'].resolve()
        local=(root/'本地非目标椎体_不需上传').resolve()
        assert local.is_relative_to(root)
        local.mkdir(exist_ok=True)
        for result in context.get('resolved_results',context['state']['results']):
            if result['state']!='verified_and_exported':
                continue
            path=root/'本地质控与空间信息'/(result['case_id']+'_npy.json')
            manifest=read(path)
            for row in manifest['vertebrae']:
                if row['export_state']!='upload' or row['vertebra'] in wanted:
                    continue
                source=Path(row['export_file']).resolve()
                assert source.parent==delivery and source.suffix=='.npy'
                target=(local/source.name).resolve()
                assert target.parent==local
                if source.exists():
                    assert file_hash(source)==row['sha256']
                if target.exists():
                    assert file_hash(target)==row['sha256']
                else:
                    assert source.exists()
                    temp=target.with_name('.'+target.name+'.'+uuid.uuid4().hex[:8]+'.tmp')
                    shutil.copyfile(source,temp)
                    assert file_hash(temp)==row['sha256']
                    temp.rename(target)
                if source.exists():
                    source.unlink()
                row.update(export_state='excluded_not_requested',export_file=str(target.relative_to(root)),
                           delivery_filter_version=ledger['delivery_filter_version'])
                moved+=1
            manifest['counts']=dict(Counter(r['export_state'] for r in manifest['vertebrae']))
            manifest['final_delivery_targets']=wanted
            manifest['delivery_filter_version']=ledger['delivery_filter_version']
            atomic_json(path,manifest)
            result['counts']=manifest['counts']
        context['state']['final_delivery_targets']=wanted
        context['state']['delivery_filter_version']=ledger['delivery_filter_version']
        context['state']['upload_npy_count']=len(list(delivery.glob('*.npy')))
        context['state']['upload_bytes']=sum(p.stat().st_size for p in delivery.glob('*.npy'))
        atomic_json(root/'批处理状态.json',context['state'])
    print('NON_TARGET_FILES_PRESERVED_LOCALLY',moved,flush=True)


if __name__=='__main__':
    apply(previous_only='--previous-only' in sys.argv)
