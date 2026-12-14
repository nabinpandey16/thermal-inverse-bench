import unittest
import numpy as np
from model import design,simulate,inverse

class TestInverse(unittest.TestCase):
    def test_boundary_conditions(self):
        np.testing.assert_allclose(design(.1,x=np.array([0.,1.])),0,atol=1e-14)
    def test_initial_condition(self):
        np.testing.assert_allclose(design(.1,t=np.array([0.])),design(.2,t=np.array([0.])))
    def test_noiseless_recovery(self):
        for a in [.03,.1,.24]:
            y=design(a)@np.array([1.,-.2,.3])
            self.assertAlmostEqual(inverse(y),a,places=6)
    def test_seed(self):
        x,y=simulate(10,3); X,Y=simulate(10,3)
        np.testing.assert_array_equal(x,X); np.testing.assert_array_equal(y,Y)
    def test_noise_recovery(self):
        x,y=simulate(30,9,noise=.02)
        self.assertLess(np.mean(np.abs([inverse(r)-a for r,a in zip(x,y)])),.01)

if __name__=="__main__": unittest.main()
