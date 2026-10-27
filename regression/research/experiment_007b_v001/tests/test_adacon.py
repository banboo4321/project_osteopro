"""Numerical reference and invariance tests for the transferred loss."""
import sys
import unittest
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run import Adapter, adacon, tensor_hash


class LossTests(unittest.TestCase):
    def test_adacon_matches_scalar_reference_and_has_finite_gradients(self):
        torch.manual_seed(42)
        raw=torch.randn(6,5,requires_grad=True);z=F.normalize(raw,dim=1)
        labels=torch.tensor([.7,.7,1.,1.,1.3,1.3],dtype=torch.float64)
        ranks=torch.tensor([1/3,1/3,2/3,2/3,1.,1.])
        actual=adacon(z,labels,ranks,2.)
        a=z.detach().numpy();reference=[]
        for i in range(6):
            den=sum(np.exp(2*(float(a[i]@a[j])+2*abs(float(ranks[i]-ranks[j])))) for j in range(6) if j!=i)
            positives=[j for j in range(6) if j!=i and labels[j]==labels[i]]
            reference.append(np.log(den)-np.mean([2*(a[i]@a[j]) for j in positives]))
        self.assertAlmostEqual(float(actual),float(np.mean(reference)),places=5)
        actual.backward();self.assertTrue(torch.isfinite(raw.grad).all())

    def test_identical_initialization_and_zero_residual(self):
        states=[]
        for _ in range(3):
            torch.manual_seed(49);m=Adapter(9,64,32);states.append(tensor_hash(m.state_dict()))
            p,z=m(torch.randn(6,9))
            self.assertTrue(torch.equal(p,torch.zeros(6)))
            self.assertTrue(torch.allclose(z.norm(dim=1),torch.ones(6),atol=1e-6))
        self.assertEqual(len(set(states)),1)


if __name__=='__main__':unittest.main()
