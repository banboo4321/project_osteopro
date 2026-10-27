import copy
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
import torch
import yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from bmd5.data import make_partitions,fold_frames,fit_scalers
from bmd5.models import build_model,matched_initialization
from bmd5.engine import local_loss
from bmd5.postprocess import masks_for_patient


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.cfg=yaml.safe_load((Path(__file__).resolve().parents[1]/'configs/study.yaml').read_text())
        self.sc={'raw_statistics_mean':[1.,2.],'raw_statistics_std':[2.,3.],'target_mean':1.,'target_std':.2}
        torch.set_num_threads(2)

    def test_nested_splits_disjoint_reproducible_and_outer_once(self):
        f=pd.DataFrame({'patient_id':[f'p{i:03d}' for i in range(330)],'target':np.linspace(.5,1.5,330)})
        a=make_partitions(f,self.cfg['study']);pd.testing.assert_frame_equal(a,make_partitions(f,self.cfg['study']))
        for fold in range(5):
            x=fold_frames(f,a,fold)
            assert len(x['train'])==211 and len(x['inner_val'])==53 and len(x['outer'])==66
            assert not set(x['train'].patient_id)&set(x['outer'].patient_id)
            assert not set(x['inner_val'].patient_id)&set(x['outer'].patient_id)
        self.assertEqual(a[a.role.eq('outer')].patient_id.nunique(),330)

    def test_scalers_ignore_outer_values(self):
        train=pd.DataFrame({'patient_id':['a','b'],'target':[.8,1.2]})
        stats=pd.DataFrame({'patient_id':['a','b','outside'],'mean':[1.,3.,1e9],'std':[2.,4.,1e8]})
        a=fit_scalers(train,stats);stats.loc[2,['mean','std']]=-1e9
        self.assertEqual(a,fit_scalers(train,stats));self.assertEqual(a['training_ids'],['a','b'])

    def test_auxiliary_matches_reference_initialization_rng_and_inference(self):
        torch.manual_seed(42);plain=build_model(self.cfg,self.sc,'transformer');rng=torch.get_rng_state().clone()
        torch.manual_seed(42);aux=build_model(self.cfg,self.sc,'transformer_aux')
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertTrue(matched_initialization(aux,self.cfg,self.sc,'transformer_aux',42)['all_common_tensors_identical'])
        x=torch.randn(2,7,128);valid=torch.tensor([[1,0,1,0,1,0,1],[1,1,1,1,1,1,1]],dtype=torch.bool)
        plain.eval();aux.eval();torch.testing.assert_close(plain.fuse(x,valid),aux.fuse(x,valid),atol=0,rtol=0)
        x.requires_grad_();local_loss(aux,x,valid,torch.tensor([.1,.2]),1.).sum().backward()
        self.assertTrue((x.grad[valid].abs().sum(-1)>0).all());self.assertTrue((x.grad[~valid]==0).all())

    def test_masks_reproducible_and_no_fake_patients(self):
        a=masks_for_patient('anonymous',self.cfg['analysis']);self.assertEqual(a,masks_for_patient('anonymous',self.cfg['analysis']))
        self.assertEqual(len(a),25)
        self.assertEqual(sum(r['pattern']=='random' and r['n_retained']==6 for r in a),7)
        self.assertTrue(all(r['mask_bits'].count('1')==r['n_retained'] for r in a))

    def test_gap_and_gate_padding(self):
        valid=torch.tensor([[1,1,0,0,1,0,0]],dtype=torch.bool)
        for method in ('gap_matched','gated_mil'):
            torch.manual_seed(42);model=build_model(self.cfg,self.sc,method).eval()
            self.assertTrue(matched_initialization(model,self.cfg,self.sc,method,42)['all_common_tensors_identical'])
            tokens=torch.randn(1,7,128);changed=tokens.clone();changed[~valid]=1e8
            torch.testing.assert_close(model.fuse(tokens,valid),model.fuse(changed,valid),atol=0,rtol=0)
        weights=model.attention_weights(tokens,valid)
        torch.testing.assert_close(weights.sum(1),torch.ones(1));self.assertTrue((weights[~valid]==0).all())

    def test_legacy_uses_only_real_selected_patches_and_no_neighbor_copy(self):
        model=build_model(self.cfg,self.sc,'legacy_stats').eval()
        batch={'images':torch.ones(3,1,4,8,8),'statistics':torch.tensor([[1.,2.]]*3),
               'patient_indices':torch.tensor([0,0,0]),'levels':torch.tensor([6,8,12]),'patient_id':['a']}
        vol,meta=model.patient_input(batch)
        self.assertEqual(tuple(vol.shape),(1,2,28,8,8));self.assertTrue((vol[0,0,4:8]==0).all())
        self.assertEqual(meta[0,-7:].tolist(),[1,0,1,0,0,0,1])
        override=torch.tensor([[1,0,1,0,0,0,0]],dtype=torch.bool)
        changed,_=model.patient_input(batch,override)
        self.assertTrue((changed[0,0,24:28]==0).all())


if __name__=='__main__':unittest.main()
