"""Fixed-budget training: inner selection followed by sealed outer evaluation."""
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from .data import PatientSetDataset, collate_patients
from .models import build_model, matched_initialization, forward_batch
from .density import patient_weights
from .reference.common import seed_all, seed_worker, capture_rng, json_write, sha256, event
from .reference.reporting import metrics, prediction_figures, training_figures


def loader(frame, config, stats, training, generator, batch_size=None):
    workers=config['training']['workers']
    return DataLoader(PatientSetDataset(frame,config,stats,training),
                      batch_size=batch_size or config['training']['patient_batch_size'],shuffle=training,
                      num_workers=workers,collate_fn=collate_patients,pin_memory=True,
                      worker_init_fn=seed_worker,generator=generator,persistent_workers=False,
                      **({'prefetch_factor':2} if workers else {}))


def device(batch):
    return {k:v.cuda(non_blocking=True) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}


def local_loss(model, tokens, valid, target, delta):
    estimates=model.local_predictions(tokens).float()
    per_token=F.huber_loss(estimates,target[:,None].expand_as(estimates),delta=delta,reduction='none')
    return (per_token*valid).sum(1)/valid.sum(1)


@torch.inference_mode()
def predict(model, frame, config, stats, scalers, method, warmup=False, batch_size=None):
    model.eval(); rows=[]; loss_sum=0.0
    truth=frame.set_index('patient_id').target.to_dict()
    dl=loader(frame,config,stats,False,torch.Generator().manual_seed(99),batch_size)
    for batch in dl:
        batch=device(batch)
        with torch.autocast('cuda',dtype=torch.bfloat16):out,_,_=forward_batch(model,batch,method,warmup)
        target=(batch['target']-scalers['target_mean'])/scalers['target_std']
        loss_sum+=float(F.huber_loss(out.float(),target,delta=config['training']['huber_delta'],reduction='sum'))
        y=out.float().cpu().numpy()*scalers['target_std']+scalers['target_mean']
        rows.extend({'patient_id':pid,'y_true':float(truth[pid]),'y_pred':float(v),'n_levels':n,'image_source':src}
                    for pid,v,n,src in zip(batch['patient_id'],y,batch['n_levels'],batch['image_source']))
    return loss_sum/len(rows),pd.DataFrame(rows)


def rates(optimizer, config, epoch):
    t=config['training']
    if epoch<=t['warmup_epochs']:lr=[t['warmup_learning_rate']]*2
    else:
        x=(epoch-t['warmup_epochs']-1)/max(1,t['epochs']-t['warmup_epochs']-1)
        m=t['minimum_learning_rate_ratio']+(1-t['minimum_learning_rate_ratio'])*(1+np.cos(np.pi*x))/2
        lr=[t['encoder_learning_rate']*m,t['fusion_learning_rate']*m]
    for group,value in zip(optimizer.param_groups,lr):group['lr']=float(value)
    return list(map(float,lr))


def epoch_train(model,dl,optimizer,config,scalers,method,warmup):
    model.train(); optimizer.zero_grad(set_to_none=True)
    total=global_total=local_total=0.; count=pending=steps=0
    t=config['training']
    for step,batch in enumerate(dl,1):
        batch=device(batch); n=len(batch['patient_id'])
        y=(batch['target']-scalers['target_mean'])/scalers['target_std']
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out,tokens,valid=forward_batch(model,batch,method,warmup)
            auxiliary=local_loss(model,tokens,valid,y,t['huber_delta']) if method=='transformer_aux' and not warmup else None
        global_error=F.huber_loss(out.float(),y,delta=t['huber_delta'],reduction='none')
        loss=global_error if auxiliary is None else global_error+config['model']['auxiliary_weight']*auxiliary
        if not warmup:loss=loss*patient_weights(batch['patient_id'],config,loss.device)
        if not torch.isfinite(loss).all():raise FloatingPointError('Nonfinite patient objective')
        loss.sum().backward(); pending+=n; count+=n; steps+=1
        total+=float(loss.detach().sum()); global_total+=float(global_error.detach().sum())
        if auxiliary is not None:local_total+=float(auxiliary.detach().sum())
        if steps==t['accumulation_steps'] or step==len(dl):
            for p in model.parameters():
                if p.grad is not None:p.grad.div_(pending)
            torch.nn.utils.clip_grad_norm_(model.parameters(),t['gradient_clip_norm'],error_if_nonfinite=True)
            optimizer.step(); optimizer.zero_grad(set_to_none=True); pending=steps=0
    return {'train_loss':total/count,'train_global_loss':global_total/count,'train_aux_loss':local_total/count}


def save_weight(path, state):
    temp=path.with_suffix('.pt.tmp'); torch.save(state,temp); os.replace(temp,path)


def run_training(run, group, config, frames, stats, scalers, method, seed, fold, inventory):
    run.mkdir(parents=True,exist_ok=False); (run/'checkpoints').mkdir()
    json_write(run/'status.json',{'status':'training','epoch':0,'method':method,'seed':seed,'fold':fold,'outer_evaluated':False})
    import yaml
    (run/'config.resolved.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
    json_write(run/'scalers.json',scalers)
    provenance={'seed':seed,'fold':fold,'method':method,'source_inventory':inventory,'data_manifest_sha256':config['study']['manifest_sha256'],
                'partition_sha256':sha256(group/'partitions.csv'),'inner_training_ids':sorted(frames['train'].patient_id),
                'inner_validation_ids':sorted(frames['inner_val'].patient_id),'outer_ids':sorted(frames['outer'].patient_id),
                'holdout_images_read':False,'pretrained_weights_loaded':False}
    assert not set(provenance['inner_training_ids'])&set(provenance['inner_validation_ids'])
    assert not (set(provenance['inner_training_ids'])|set(provenance['inner_validation_ids']))&set(provenance['outer_ids'])
    json_write(run/'provenance.json',provenance)
    seed_all(seed,True); model=build_model(config,scalers,method)
    json_write(run/'initialization_audit.json',matched_initialization(model,config,scalers,method,seed))
    model=model.cuda(); seed_all(seed+1000,True)
    generator=torch.Generator().manual_seed(seed+2000)
    dl=loader(frames['train'],config,stats,True,generator)
    encoder_ids={id(p) for p in model.encoder.parameters()}
    optimizer=torch.optim.AdamW([{'params':list(model.encoder.parameters())},
                               {'params':[p for p in model.parameters() if id(p) not in encoder_ids]}],
                              lr=config['training']['warmup_learning_rate'],weight_decay=config['training']['weight_decay'])
    history=[]; best=float('inf'); selected=None; best_pred=None; start=time.monotonic()
    for epoch in range(1,config['training']['epochs']+1):
        lr=rates(optimizer,config,epoch); warmup=epoch<=config['training']['warmup_epochs']
        result=epoch_train(model,dl,optimizer,config,scalers,method,warmup)
        val_loss,pred=predict(model,frames['inner_val'],config,stats,scalers,method,warmup)
        m=metrics(pred.y_true,pred.y_pred)
        row={'epoch':epoch,'phase':'warmup' if warmup else 'joint',**result,'val_loss':val_loss,
             'val_mae':m['mae'],'val_rmse':m['rmse'],'val_r2':m['r2'],'encoder_lr':lr[0],'fusion_lr':lr[1]}
        assert np.isfinite([v for k,v in row.items() if k!='phase']).all()
        history.append(row); pd.DataFrame(history).to_csv(run/'history.csv',index=False)
        if not warmup and m['mae']<best:
            best=m['mae']; selected=epoch; best_pred=pred.copy()
            state={'role':'best_inner_validation_model','model':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                   'epoch':epoch,'method':method,'seed':seed,'fold':fold,'scalers':scalers,'config':config,'provenance':provenance}
            save_weight(run/'checkpoints/best.pt',state)
            pred.to_csv(run/'inner_predictions.csv',index=False)
            json_write(run/'inner_metrics.json',{**m,'selected_epoch':epoch,'selection_scope':'inner validation only'})
        save_weight(run/'checkpoints/last.pt',{'role':'last_resumable','epoch':epoch,'model':model.state_dict(),'optimizer':optimizer.state_dict(),
                                             'rng':capture_rng(),'loader_rng':generator.get_state(),'history':history,
                                             'best_epoch':selected,'best_inner_mae':best,'config':config,'provenance':provenance})
        if epoch==config['training']['warmup_epochs'] and method!='legacy_stats':
            ref='transformer' if method in ('transformer_aux','gap_matched') else 'mean'
            ref_path=run.parent/ref/'history.csv'
            if ref_path.exists() and ref_path!=run/'history.csv':
                columns=['train_loss','val_loss','val_mae','val_rmse','val_r2']
                a=pd.DataFrame(history)[columns].to_numpy()
                b=pd.read_csv(ref_path,float_precision='round_trip').head(epoch)[columns].to_numpy()
                assert np.array_equal(a,b),f'Actual warmup mismatch: {method}/{ref}'
                json_write(run/'warmup_check.json',{'reference':ref,'epochs':epoch,'all_exact':True,'max_absolute_difference':0.0})
            else:json_write(run/'warmup_check.json',{'reference_role':True,'epochs':epoch,'history_saved':True})
        json_write(run/'status.json',{'status':'training','epoch':epoch,'method':method,'seed':seed,'fold':fold,
                                     'best_epoch':selected,'best_inner_mae':best if np.isfinite(best) else None,'outer_evaluated':False})
        event(group/'events.jsonl','epoch',fold=fold,seed=seed,method=method,**row)
        print(f'fold={fold} seed={seed} method={method} epoch={epoch} inner_mae={m["mae"]:.6f}',flush=True)
    state=torch.load(run/'checkpoints/best.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(state['model'])
    _,replay=predict(model,frames['inner_val'],config,stats,scalers,method)
    assert np.array_equal(best_pred.y_pred.to_numpy(),replay.y_pred.to_numpy()),'Best checkpoint replay differs'
    selected_hash=sha256(run/'checkpoints/best.pt')
    json_write(run/'inner_replay.json',{'exact':True,'checkpoint_sha256':selected_hash})
    event(group/'events.jsonl','outer_evaluation_started_after_inner_selection',fold=fold,seed=seed,method=method,selected_epoch=selected)
    _,outer=predict(model,frames['outer'],config,stats,scalers,method,batch_size=1)
    outer['fold']=fold; outer['seed']=seed; outer['method']=method
    outer.to_csv(run/'outer_predictions.csv',index=False)
    json_write(run/'outer_metrics.json',{**metrics(outer.y_true,outer.y_pred),'checkpoint_sha256':selected_hash,'used_for_selection':False})
    _,train=predict(model,frames['train'],config,stats,scalers,method,batch_size=1)
    train.to_csv(run/'training_predictions.csv',index=False)
    json_write(run/'training_metrics.json',metrics(train.y_true,train.y_pred))
    prediction_figures(outer,run/'figures',f'Outer fold {fold}; {method}; seed {seed}; inner-selected')
    training_figures(history,run/'figures',config['training']['warmup_epochs'])
    status={'status':'postprocessing','epoch':config['training']['epochs'],'method':method,'seed':seed,'fold':fold,'best_epoch':selected,
            'best_checkpoint_sha256':selected_hash,'inner_replay_exact':True,'outer_evaluated':True,'holdout_evaluated':False,
            'n_inner_train':len(frames['train']),'n_inner_val':len(frames['inner_val']),'n_outer':len(outer),
            'parameters':sum(p.numel() for p in model.parameters()),'training_seconds':time.monotonic()-start}
    json_write(run/'status.json',status)
    return model,outer,status
