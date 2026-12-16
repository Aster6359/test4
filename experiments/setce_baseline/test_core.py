import unittest,random,itertools
import torch
from core import quality,construct_sets,ranking_pairs,compatibility_loss,beam_search,ParaSet

class BaselineTests(unittest.TestCase):
 def test_paper_ordering(self):
  sets=[(0,1),(0,1,2),(0,),(0,2),(2,)]
  self.assertEqual(sorted(sets,key=lambda s:quality(s,{0,1}),reverse=True),sets)
 def test_objective_zero_when_all_required_margins_met(self):
  s=[(0,1),(0,1,2),(0,),(0,2),(2,)]
  self.assertEqual(compatibility_loss(torch.tensor([4.,3.,2.,1.,0.]),s,{0,1},.5).item(),0.)
 def test_objective_pushes_gold_up(self):
  scores=torch.zeros(5,requires_grad=True);s=[(0,1),(0,1,2),(0,),(0,2),(2,)]
  compatibility_loss(scores,s,{0,1},.5).backward();self.assertLess(scores.grad[0].item(),0)
 def test_equal_quality_not_falsely_ordered(self):
  s=[(0,1),(0,),(1,)]
  _,fine=ranking_pairs(s,{0,1});self.assertNotIn((1,2),fine);self.assertNotIn((2,1),fine)
 def test_set_perturbations_and_remote_overlap(self):
  s=construct_sets([0,1],[2,3],[(0,4)],random.Random(1))
  self.assertIn((0,1),s);self.assertTrue(any(set(x)>{0,1} for x in s))
  self.assertTrue(any(set(x)<{0,1} for x in s));self.assertIn((0,4),s)
  self.assertEqual(quality((0,4),{0,1})[0],.5)
 def test_beam_keeps_good_short_sets(self):
  score=lambda sets:[10. if s==(1,) else -len(s) for s in sets]
  best,cache=beam_search(4,score,max_size=4)
  self.assertEqual(best[0],(1,));self.assertTrue(any(len(s)==4 for s in cache))
 def test_no_duplicate_set_scoring(self):
  seen=[]
  def score(ss):seen.extend(ss);return [-len(s) for s in ss]
  beam_search(5,score);self.assertEqual(len(seen),len(set(seen)))
 def test_paraset_cache_equals_direct_and_is_invariant(self):
  torch.manual_seed(1);m=ParaSet(16,4).eval();q=torch.randn(16);d=torch.randn(4,16)
  direct=m(q,d,[(0,2)]);cached=m.from_cache(m.cache(q,d),[(0,2)])
  self.assertTrue(torch.allclose(direct,cached,atol=1e-6))
  self.assertTrue(torch.allclose(direct,m(q,d,[(2,0)]),atol=1e-6))
 def test_no_hop_or_gold_input_required_for_search(self):
  best,cache=beam_search(3,lambda ss:[sum(s) for s in ss],max_size=20)
  self.assertTrue(best);self.assertTrue(all(0<len(s)<=3 for s in cache))
if __name__=='__main__':unittest.main()
