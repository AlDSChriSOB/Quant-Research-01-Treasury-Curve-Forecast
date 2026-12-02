import unittest
import run
class Tests(unittest.TestCase):
    def test_observed_replay(self):
        rows=run.source((run.ROOT/'rates.csv').read_bytes())
        f,m=run.evaluate(rows)
        self.assertEqual(m['held_out_nonoverlapping_forecasts'],148)
        self.assertAlmostEqual(m['no_change_mae_bp'],6.824,places=3)
        self.assertTrue(all(train<=origin<target for origin,target,_,_,_,train in f))
    def test_fixed_later_sample(self):
        rows=run.source((run.ROOT/'rates.csv').read_bytes())
        f,_=run.evaluate(rows)
        self.assertTrue(all(a[1]<=b[0] for a,b in zip(f,f[1:])))
if __name__=='__main__': unittest.main()
