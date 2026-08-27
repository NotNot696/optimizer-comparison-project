import unittest
import numpy as np

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.optimizers import (
    SGD,
    AdaGrad,
    Adam,
    Momentum,
    Nesterov,
    RMSProp,
    get_optimizer,
)


class TestOptimizers(unittest.TestCase):

    def setUp(self):
        self.w = 1.0
        self.b = 2.0
        self.dw = 0.5
        self.db = -0.3
        self.lr = 0.01

    def test_sgd(self):
        sgd = SGD(learning_rate=self.lr)
        w_new, b_new = sgd.update(self.w, self.b, self.dw, self.db)

        self.assertAlmostEqual(w_new, 0.995, places=3)
        self.assertAlmostEqual(b_new, 2.003, places=3)

    def test_momentum(self):
        mom = Momentum(learning_rate=self.lr, alpha=0.9)
        w_new, b_new = mom.update(self.w, self.b, self.dw, self.db)

        self.assertAlmostEqual(w_new, 0.995, places=3)

        w_new, b_new = mom.update(w_new, b_new, self.dw, self.db)

        self.assertAlmostEqual(w_new, 0.9855, places=3)

    def test_nesterov(self):
        nest = Nesterov(learning_rate=self.lr, alpha=0.9)

        w_new, b_new = nest.update(self.w, self.b, self.dw, self.db)

        self.assertAlmostEqual(w_new, 0.995, places=3)
        self.assertAlmostEqual(b_new, 2.003, places=3)

    def test_adagrad(self):
        adagrad = AdaGrad(learning_rate=self.lr)

        w_new, b_new = adagrad.update(self.w, self.b, self.dw, self.db)

        self.assertAlmostEqual(w_new, 0.99, places=3)

    def test_rmsprop(self):
        rmsprop = RMSProp(learning_rate=self.lr, rho=0.9)

        w_new, b_new = rmsprop.update(self.w, self.b, self.dw, self.db)

        self.assertAlmostEqual(w_new, 0.9684, places=3)

    def test_adam(self):
        adam = Adam(learning_rate=0.001, beta1=0.9, beta2=0.999)

        w_new, b_new = adam.update(self.w, self.b, self.dw, self.db)

        self.assertAlmostEqual(w_new, 0.999, places=3)
        self.assertAlmostEqual(b_new, 2.001, places=3)  

    def test_get_optimizer(self):
        for name in ['sgd', 'momentum', 'nesterov', 'adagrad', 'rmsprop', 'adam']:
            optimizer = get_optimizer(name)
            self.assertIsNotNone(optimizer)

        with self.assertRaises(ValueError):
            get_optimizer('invalid_name')


if __name__ == '__main__':
    unittest.main()