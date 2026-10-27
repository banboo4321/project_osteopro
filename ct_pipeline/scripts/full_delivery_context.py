"""Read explicit per-case configuration versions after a user scope change."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def batches(require_finished=True):
    ledger_path=ROOT/'reports/scope_change_T6-T12/ledger.json'
    if ledger_path.exists():
        ledger=read(ledger_path)
        items=[]
        for prefix,cases_key in [('first','previous_completed_cases'),('second','remaining_cases')]:
            root=Path(ledger[prefix+'_stage_root'])
            state=read(root/'批处理状态.json')
            assert state['run_fingerprint']==ledger[prefix+'_stage_fingerprint']
            result_cases=set(r['case_id'] for r in state['results'])
            if prefix=='second' and not require_finished:
                assert result_cases.issubset(ledger[cases_key])
            else:
                assert result_cases==set(ledger[cases_key])
            if prefix=='second' and require_finished:
                assert state['state']=='completed_with_review_items','BATCH_NOT_FINISHED'
            items.append({'root':root,'state':state,'config':read(Path(state['run_directory'])/'configuration.json')['config']})
        assert set(ledger['previous_completed_cases']).isdisjoint(ledger['remaining_cases'])
        for retry in ledger.get('retry_batches',[]):
            root=Path(retry['root'])
            if not (root/'批处理状态.json').exists() and not require_finished:
                continue
            state=read(root/'批处理状态.json')
            assert state['run_fingerprint']==retry['fingerprint']
            if require_finished:
                assert state['state']=='completed_with_review_items','RETRY_NOT_FINISHED'
            results=state['results']
            assert {r['case_id'] for r in results}.issubset(retry['cases'])
            for r in results:
                for previous in items:
                    prior=previous.get('resolved_results',previous['state']['results'])
                    if any(old['case_id']==r['case_id'] for old in prior):
                        assert all(old['state']!='verified_and_exported' for old in prior if old['case_id']==r['case_id'])
                        previous['resolved_results']=[old for old in prior if old['case_id']!=r['case_id']]
            items.append({'root':root,'state':state,'config':read(Path(state['run_directory'])/'configuration.json')['config'], 'resolved_results':results})
        return items
    config=read(ROOT/'configs/full.authorized.json')
    root=(ROOT/'configs'/config['output_dir']).resolve()
    state=read(root/'批处理状态.json')
    if require_finished:
        assert state['state']=='completed_with_review_items','BATCH_NOT_FINISHED'
    return [{'root':root,'state':state,'config':config}]
