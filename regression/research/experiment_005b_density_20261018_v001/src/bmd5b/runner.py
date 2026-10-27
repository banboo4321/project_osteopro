"""Registration, isolated numerical preflight and a single-GPU finite queue."""
import argparse
import copy
import fcntl
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from .reference.common import json_write,sha256,event,environment,seed_all,utc_now
from .data import read_inputs,make_partitions,fold_frames,fit_scalers
from .models import build_model,matched_initialization,forward_batch
from .engine import loader,device,local_loss,run_training
from .postprocess import analyze_missingness,cheap_baselines
from .analysis import report,export_results

PROJECT=Path(__file__).resolve().parents[2]


def inventory():
    paths=[p for d in ('src','scripts','tests','configs') for p in (PROJECT/d).rglob('*') if p.is_file() and p.suffix!='.pyc' and '__pycache__' not in p.parts]
    paths += [PROJECT/n for n in ('README.md','docs/protocol.md','docs/literature.md')]
    return {str(p.relative_to(PROJECT)).replace('\\','/'):sha256(p) for p in sorted(paths)}


def verify_sources(group):
    expected=json.loads((group/'registration.json').read_text())['source_inventory']
    assert inventory()==expected,'Frozen experiment005 source changed'
    assert sha256(group/'config.yaml')==json.loads((group/'registration.json').read_text())['config_sha256']
    assert sha256(group/'partitions.csv')==json.loads((group/'registration.json').read_text())['partition_sha256']
    return expected


def integrity(stats,group,phase):
    records=[]
    for r in stats.itertuples(index=False):
        found=sha256(r.path)
        if found!=r.sha256:raise ValueError(f'Development input changed; patient={r.patient_id} level={r.level}')
        records.append({'patient_id':r.patient_id,'level':r.level,'sha256':r.sha256,'checked_sha256':found,'unchanged':True})
    pd.DataFrame(records).to_csv(group/f'input_integrity_{phase}.csv',index=False)
    json_write(group/f'input_integrity_{phase}.json',{'utc':utc_now(),'n_development_patches':len(records),'all_unchanged':True,'holdout_images_read':False})


def preflight(config,destination):
    destination.mkdir(parents=True,exist_ok=False)
    frame,stats,_=read_inputs(config);parts=make_partitions(frame,config['study']);frames=fold_frames(frame,parts,0)
    scalers=fit_scalers(frames['train'],stats)
    records=[]
    for method in config['study']['primary_methods']:
        seed_all(42,True);model=build_model(config,scalers,method)
        init=matched_initialization(model,config,scalers,method,42)
        model=model.cuda().train();torch.cuda.reset_peak_memory_stats()
        batch=device(next(iter(loader(frames['train'][frames['train'].n_levels.eq(7)].iloc[:2],config,stats,False,torch.Generator().manual_seed(7)))))
        target=(batch['target']-scalers['target_mean'])/scalers['target_std']
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred,tokens,valid=forward_batch(model,batch,method)
            loss=torch.nn.functional.huber_loss(pred.float(),target)
            if method=='transformer_aux':loss=loss+config['model']['auxiliary_weight']*local_loss(model,tokens,valid,target,1.).mean()
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4);optimizer.step()
        assert all(torch.isfinite(p).all() for p in model.parameters())
        row={'method':method,'loss':float(loss.detach()),'gradient_norm':float(norm),'parameters':sum(p.numel() for p in model.parameters()),
             'peak_gib':torch.cuda.max_memory_allocated()/2**30,'actual_patients':2,'inner_training_only':True,'initialization':init}
        records.append(row);print(json.dumps(row),flush=True)
        del optimizer,model,batch,loss,pred,tokens,valid;torch.cuda.empty_cache()
    # Real end-to-end smoke test uses six COMPLETE INNER-TRAINING patients,
    # partitioned into temporary roles; no actual outer images or labels used.
    patients=frames['train'][frames['train'].n_levels.eq(7)].head(6)
    assert len(patients)==6
    smoke_frames={role:patients.iloc[2*i:2*i+2].copy() for i,role in enumerate(('train','inner_val','outer'))}
    smoke=copy.deepcopy(config);smoke['training']['epochs']=12
    smoke_scalers=fit_scalers(smoke_frames['train'],stats)
    smoke_group=destination/'integration';smoke_group.mkdir()
    pd.DataFrame([{'patient_id':pid,'temporary_role':role} for role,d in smoke_frames.items() for pid in d.patient_id]).to_csv(smoke_group/'partitions.csv',index=False)
    model,pred,status=run_training(smoke_group/'runs/mean',smoke_group,smoke,smoke_frames,stats,smoke_scalers,'mean',42,0,inventory())
    assert status['inner_replay_exact'] and status['epoch']==12
    analyze_missingness(model,smoke_group/'runs/mean',smoke_frames['outer'],stats,smoke_scalers,smoke,'mean',pred)
    del model;torch.cuda.empty_cache()
    json_write(destination/'preflight.json',{'utc':utc_now(),'status':'passed','checks':records,'temporary_models_discarded':True,'holdout_images_read':False,
                                           'integration_12epochs_warmup_selection_replay_masks':'passed; all6 patients from inner training; temporary roles only'})


def register(config,path,preflight_path):
    root=Path(config['study']['output_root']); group=root/config['study']['name'];group.mkdir(parents=True,exist_ok=False)
    assert json.loads((preflight_path/'preflight.json').read_text())['status']=='passed'
    frame,stats,held=read_inputs(config);parts=make_partitions(frame,config['study'])
    (group/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
    parts.to_csv(group/'partitions.csv',index=False);frame.to_csv(group/'development_manifest.csv',index=False)
    stats.to_csv(group/'patch_statistics.csv',index=False)
    inv=inventory()
    for relative in inv:
        target=group/'source_snapshot'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(PROJECT/relative,target)
    shutil.copyfile(preflight_path/'preflight.json',group/'preflight.json')
    json_write(group/'environment.json',environment())
    schedule=[]
    for fold in range(5):
        for method in config['study']['primary_methods']:schedule.append({'fold':fold,'seed':42,'method':method})
    for seed in config['study']['repeat_seeds']:
        for fold in range(5):
            for method in config['study']['repeat_methods']:schedule.append({'fold':fold,'seed':seed,'method':method})
    assert len(schedule)==config['study']['planned_fits']==50
    json_write(group/'schedule.json',schedule)
    json_write(group/'registration.json',{'utc':utc_now(),'source_inventory':inv,'config_sha256':sha256(group/'config.yaml'),
                                         'partition_sha256':sha256(group/'partitions.csv'),'planned_fits':len(schedule),
                                         'n_development_patients':330,'n_reserved_holdout':len(held),'holdout_images_read':False,
                                         'primary_contrast':['transformer','transformer_aux'],'all_models_from_scratch':True})
    integrity(stats,group,'before')
    json_write(group/'group_status.json',{'status':'registered','completed_fits':0,'planned_fits':50,'holdout_evaluated':False})
    report(group);print(str(group),flush=True)
    return group


def execute(group):
    with (group/'execution.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=json.loads((group/'group_status.json').read_text())
        assert state['status']=='registered','Only a freshly registered queue may execute; no automatic restart'
        config=yaml.safe_load((group/'config.yaml').read_text());frame,stats,_=read_inputs(config)
        parts=pd.read_csv(group/'partitions.csv',dtype={'patient_id':str});inv=verify_sources(group)
        schedule=json.loads((group/'schedule.json').read_text())
        current=None; completed=0
        try:
            for item in schedule:
                if shutil.disk_usage(group).free<config['study']['minimum_free_disk_gb']*2**30:raise RuntimeError('Disk below registered floor; no automatic cleanup')
                verify_sources(group);fold,seed,method=item['fold'],item['seed'],item['method']
                state={'status':'running','utc':utc_now(),'completed_fits':completed,'planned_fits':50,**item,'holdout_evaluated':False}
                json_write(group/'group_status.json',state);event(group/'events.jsonl','fit_started',**item)
                frames=fold_frames(frame,parts,fold);scalers=fit_scalers(frames['train'],stats)
                fold_dir=group/'folds'/f'fold{fold}';fold_dir.mkdir(parents=True,exist_ok=True)
                baseline=fold_dir/'cheap_baselines'
                if not baseline.exists():cheap_baselines(baseline,frames,stats,scalers,config,fold)
                current=fold_dir/f'seed{seed}'/'runs'/method
                model,outer,run_state=run_training(current,group,config,frames,stats,scalers,method,seed,fold,inv)
                analyze_missingness(model,current,frames['outer'],stats,scalers,config,method,outer)
                run_state['status']='completed';run_state['postprocessing_complete']=True;json_write(current/'status.json',run_state)
                del model;torch.cuda.empty_cache();completed+=1
                state.update(completed_fits=completed);json_write(group/'group_status.json',state)
                event(group/'events.jsonl','fit_completed',**item,completed_fits=completed)
                report(group)
            verify_sources(group);integrity(stats,group,'after')
            json_write(group/'group_status.json',{'status':'completed','utc':utc_now(),'completed_fits':completed,'planned_fits':50,'holdout_evaluated':False})
            final=report(group);export_results(group,final);event(group/'events.jsonl','batch_completed',fits=completed)
        except BaseException as error:
            json_write(group/'group_status.json',{'status':'failed','utc':utc_now(),'completed_fits':completed,'planned_fits':50,'current_run':str(current),'error':repr(error),'holdout_evaluated':False})
            if current and (current/'status.json').exists():
                failure=json.loads((current/'status.json').read_text());failure.update(status='failed',error=repr(error));json_write(current/'status.json',failure)
            event(group/'events.jsonl','batch_failed',error=repr(error));raise


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['preflight','register','execute','report']);p.add_argument('--config');p.add_argument('--group');p.add_argument('--preflight');p.add_argument('--output');a=p.parse_args()
    torch.set_num_threads(4)
    if a.action in ('preflight','register'):
        config=yaml.safe_load(Path(a.config).read_text(encoding='utf-8'))
        if a.action=='preflight':preflight(config,Path(a.output))
        else:register(config,Path(a.config),Path(a.preflight))
    elif a.action=='execute':execute(Path(a.group))
    else:print(report(Path(a.group)))
