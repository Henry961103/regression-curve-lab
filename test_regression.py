import unittest
import numpy as np
from regression import fit, evaluate, split, parse_rows, demo, powers, cross_validate
from app import analyze, demo_text

class RegressionTests(unittest.TestCase):
    def test_quadratic_with_cross_term(self):
        a,b=np.meshgrid(np.linspace(-2,2,5),np.linspace(-2,2,5))
        x=np.column_stack([a.ravel(),b.ravel()])
        y=3+2*x[:,0]-.4*x[:,1]+.7*x[:,0]*x[:,1]+2*x[:,1]**2
        f=fit(x,y,np.ones(len(y)),"poly",2)
        self.assertEqual(len(powers(2,2)),6)
        np.testing.assert_allclose(f.predict(x),y,atol=1e-10)

    def test_weights_reduce_influence(self):
        x=np.arange(8.)[:,None]; y=1+2*x[:,0]; y[-1]+=50
        sigma=np.ones(8); sigma[-1]=50
        ordinary=fit(x,y,np.ones(8),"poly",1)
        weighted=fit(x,y,sigma,"poly",1)
        self.assertLess(abs(weighted.predict([[7]])[0]-15),
                        abs(ordinary.predict([[7]])[0]-15))
        same=fit(x,y,np.ones(8)*3,"poly",1)
        np.testing.assert_allclose(same.predict(x),ordinary.predict(x),atol=1e-10)

    def test_exponential(self):
        x,_y,_s=demo(2)
        y=1+2*np.exp(.4*x[:,0]-.6*x[:,1])
        f=fit(x,y,np.ones(len(y)),"exp")
        self.assertLess(np.sqrt(np.mean((f.predict(x)-y)**2)),.05)

    def test_error_handling(self):
        with self.assertRaises(ValueError):
            parse_rows("1 2 -1\n"*7,1,True)
        with self.assertRaises(ValueError):
            fit(np.ones((8,1)),np.arange(8.),np.ones(8),"poly",2)
        tr,val=split(20)
        self.assertEqual(len(set(tr)&set(val)),0)
        self.assertEqual(len(tr)+len(val),20)

    def test_cross_validation_exact_linear(self):
        x=np.arange(15.)[:,None]; y=1+2*x[:,0]; sigma=np.ones(15)
        train,valid=cross_validate(x,y,sigma,"poly",1)
        self.assertLess(valid["rmse"],1e-10)
        self.assertLess(train["rmse"],1e-10)

    def test_public_demo_model_selection(self):
        for dimensions,target in [(1,3),(2,2)]:
            r=analyze(dict(dim=dimensions,model="poly",degree=target,sigma=True,
                           weighted=True,cv=True,data=demo_text(dimensions)))
            self.assertEqual(r["winner"]["degree"],target)
            self.assertEqual(r["winner"]["model"],"poly")
            self.assertEqual(r["rank_key"],"cv_valid")
            self.assertIsNotNone(r["selected"])

    def test_holdout_overfit(self):
        x,y,s=parse_rows(demo_text(1),1,True)
        tr,val=split(len(y))
        _,t3,v3=evaluate(x,y,s,tr,val,"poly",3)
        _,t10,v10=evaluate(x,y,s,tr,val,"poly",10)
        self.assertLess(t10["wrmse"],t3["wrmse"])
        self.assertGreater(v10["wrmse"],v3["wrmse"])

if __name__=="__main__":
    unittest.main()
