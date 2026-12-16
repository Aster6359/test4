import unittest
import numpy as np
from prepare import channel
from search import mi
class InformationTests(unittest.TestCase):
 def test_entropy_identity(self):
  self.assertAlmostEqual(float(-mi(np.array([.5,.5]),np.array([[.5,.5]]),[(0,)])[0]),-.0)
 def test_deterministic_bit(self):
  p=np.array([.5,.5]);c=np.array([[.999,.001]])
  self.assertGreater(mi(p,c,[(0,)])[0],.98)
 def test_redundant_deterministic_copy(self):
  p=np.array([.4,.6]);c=np.array([[1.,0.],[1.,0.]])
  one=mi(p,c,[(0,)])[0];two=mi(p,c,[(0,1)])[0]
  self.assertAlmostEqual(one,two,places=12)
 def test_complementary_channels_add_information(self):
  p=[.25]*4;c=[[1,1,0,0],[1,0,1,0]]
  self.assertAlmostEqual(mi(p,c,[(0,1)])[0],2.)
 def test_noisy_replicates_have_diminishing_returns(self):
  p=[.5,.5];c=[[.8,.2]]*2
  one=mi(p,c,[(0,)])[0];two=mi(p,c,[(0,1)])[0]
  self.assertTrue(one<two<2*one)
 def test_chain_has_nonnegative_gains(self):
  p=np.array([.2,.3,.5]);c=np.array([[.8,.2,.3],[.1,.9,.6]])
  a=mi(p,c,[(0,)])[0];b=mi(p,c,[(0,1)])[0]
  self.assertGreaterEqual(b-a,-1e-12)
 def test_channel_finite_normalized(self):
  p,c=channel([[-.3,-2,-4],[-1,-.4,-2],[-.8,-.7,-3]])
  self.assertTrue(np.isfinite(p).all());self.assertTrue(np.isfinite(c).all())
  self.assertAlmostEqual(float(p.sum()),1);self.assertTrue(((c>=0)&(c<=1)).all())
if __name__=='__main__':unittest.main()
