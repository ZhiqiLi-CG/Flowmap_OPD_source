"""Numerical and integration-contract tests for additional teacher rewards."""
import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from types import SimpleNamespace
from teacher_grpo.reward_suite import *

class Rewards(unittest.TestCase):
    def test_classifier(self):
        x=torch.tensor([[1000.,999.,-1000.],[-3.,2.,1.]])
        y=torch.tensor([0,1]);torch.testing.assert_close(classifier_scores(x,y),x.log_softmax(1).gather(1,y[:,None])[:,0])
        self.assertTrue(torch.isfinite(classifier_scores(x,y,True)).all())
        torch.testing.assert_close(classifier_scores(x+132,y,True),classifier_scores(x,y,True),atol=1e-5,rtol=1e-5)
    def test_prototype(self):
        g=torch.Generator().manual_seed(5);r=torch.randn(6,12,generator=g)
        mu,chol=prototype_statistics(r,.1)
        x=torch.randn(4,12,generator=g);score=prototype_scores(x,mu,chol)
        delta=F.normalize(x,dim=-1)-mu;expected=-(delta*torch.linalg.solve(chol@chol.T,delta.T).T).sum(1)/12
        torch.testing.assert_close(score,expected,atol=1e-4,rtol=1e-4)
        self.assertTrue(torch.isfinite(prototype_statistics(torch.ones(5,12))[1]).all())
        self.assertAlmostEqual(float(prototype_scores(mu[None],mu)),1.,places=5)
    def test_recall(self):
        g=torch.tensor([[0.],[1.],[3.],[6.],[10.]])
        r=torch.tensor([[.5],[2.],[20.]])
        v,full=recall_contributions(g,r,1)
        self.assertAlmostEqual(float(full),2/3)
        for i in range(5):self.assertAlmostEqual(float(v[i]),float(full-manifold_recall(g[torch.arange(5)!=i],r,1)),places=6)
        with self.assertRaises(ValueError):recall_contributions(g[:4],r,3)
        perm=torch.tensor([2,0,4,1,3]);pv,pf=recall_contributions(g[perm],r,1);torch.testing.assert_close(pv,v[perm]);torch.testing.assert_close(pf,full)
    def test_diversity(self):
        x=torch.tensor([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]])
        v,full=diversity_contributions(x);self.assertAlmostEqual(float(full),4/3,places=6)
        torch.testing.assert_close(diversity_contributions(torch.ones(4,2))[0],torch.zeros(4),atol=1e-6,rtol=0)
        for i in range(4):torch.testing.assert_close(v[i],full-pairwise_diversity(x[torch.arange(4)!=i]))
    def test_existing_mmd_unchanged(self):
        a=SimpleNamespace(reward='mmd',group_size=6,num_ref=5,reward_set_size=None,rbf_bandwidth_scale=.5)
        refs=torch.randn(2,5,8);g=torch.randn(12,8);labels=torch.tensor([0]*6+[1]*6)
        suite=RewardSuite(a,None,refs,device='cpu');actual,_=suite.score({'inception':g},labels,None)
        expected=torch.cat([individual_rewards(g[:6],refs[0])[0],individual_rewards(g[6:],refs[1])[0]])
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    def test_group_order_rejected(self):
        a=SimpleNamespace(reward='mmd',group_size=3,reward_set_size=None,rbf_bandwidth_scale=.5)
        with self.assertRaises(ValueError):RewardSuite(a,None,torch.randn(2,5,8),'cpu').score({'inception':torch.randn(3,8)},torch.tensor([0,1,0]),None)
if __name__=='__main__':unittest.main()
