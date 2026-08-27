from abc import ABC, abstractmethod

import numpy as np


class Optimizer(ABC):
    def __init__(self, learning_rate=0.01):
        self.lr = learning_rate
        self.name = "BaseOptimizer"
        self.history = {"w": [], "b": [], "loss": []}

    @abstractmethod
    def update(self, w, b, dw, db):
        pass

    def reset(self):
        self.history = {"w": [], "b": [], "loss": []}

    def __repr__(self):
        return f"{self.name}(lr={self.lr})"


class SGD(Optimizer):
    def __init__(self, learning_rate=0.01):
        super().__init__(learning_rate)
        self.name="SGD"

    def update(self, w, b, dw, db):
        w_new = w - self.lr * dw
        b_new = b - self.lr * db

        return w_new, b_new


class Momentum(Optimizer):
    def __init__(self, learning_rate=0.01, alpha=0.9):
        super().__init__(learning_rate)
        self.alpha = alpha
        self.name = "Momentum"
        self.v_w = 0.0
        self.v_b = 0.0

    def reset(self):
        super().reset()
        self.v_w = 0.0
        self.v_b = 0.0

    def update(self, w, b, dw, db):
        self.v_w  = self.alpha * self.v_w - self.lr * dw
        self.v_b = self.alpha * self.v_b - self.lr * db

        w_new = w + self.v_w
        b_new = b + self.v_b

        return w_new, b_new


class Nesterov(Optimizer):
    def __init__(self, learning_rate=0.01, alpha=0.9):
        super().__init__(learning_rate)
        self.alpha = alpha
        self.name = "Nesterov"
        self.v_w = 0.0
        self.v_b = 0.0

    def reset(self):
        super().reset()
        self.v_w = 0.0
        self.v_b = 0.0

    def update(self, w, b, dw, db):
        self.v_w = self.alpha * self.v_w - self.lr * dw
        self.v_b = self.alpha * self.v_b - self.lr * db

        w_new = w + self.v_w
        b_new = b + self.v_b

        return w_new, b_new


class AdaGrad(Optimizer):
    def __init__(self, learning_rate=0.01, epsilon=1e-8):
        super().__init__(learning_rate)
        self.epsilon = epsilon
        self.name = "AdaGrad"
        self.r_w = 0.0
        self.r_b = 0.0

    def reset(self):
        super().reset()
        self.r_w = 0.0
        self.r_b = 0.0

    def update(self, w, b, dw, db):
        self.r_w += dw ** 2
        self.r_b += db ** 2

        adaptive_lr_w = self.lr / (np.sqrt(self.r_w) + self.epsilon)
        adaptive_lr_b = self.lr / (np.sqrt(self.r_b) + self.epsilon)

        w_new = w - adaptive_lr_w * dw
        b_new = b - adaptive_lr_b * db

        return w_new, b_new


class RMSProp(Optimizer):
    def __init__(self, learning_rate=0.01, rho=0.9, epsilon=1e-8):
        super().__init__(learning_rate)
        self.rho = rho
        self.epsilon = epsilon
        self.name = "RMSProp"
        self.s_w = 0.0
        self.s_b = 0.0

    def reset(self):
        super().reset()
        self.s_w = 0.0
        self.s_b = 0.0

    def update(self, w, b, dw, db):
        self.s_w = self.rho * self.s_w + (1 - self.rho) * (dw ** 2)
        self.s_b = self.rho * self.s_b + (1 - self.rho) * (db ** 2)

        adaptive_lr_w = self.lr / (np.sqrt(self.s_w) + self.epsilon)
        adaptive_lr_b = self.lr / (np.sqrt(self.s_b) + self.epsilon)
        
        w_new = w - adaptive_lr_w * dw
        b_new = b - adaptive_lr_b * db

        return w_new, b_new


class Adam(Optimizer):
    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        super().__init__(learning_rate)
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.name = "Adam"

        self.m_w = 0.0
        self.m_b = 0.0

        self.v_w = 0.0
        self.v_b = 0.0

        self.t = 0

    def reset(self):
        super().reset()
        self.m_w = 0.0
        self.m_b = 0.0
        self.v_w = 0.0
        self.v_b = 0.0
        self.t = 0

    def update(self, w, b, dw, db):
        self.t += 1

        self.m_w = self.beta1 * self.m_w + (1 - self.beta1) * dw
        self.v_w = self.beta2 * self.v_w + (1 - self.beta2) * (dw ** 2)

        m_w_hat = self.m_w / (1 - self.beta1 ** self.t)
        v_w_hat = self.v_w / (1 - self.beta2 ** self.t)

        w_new = w - self.lr * m_w_hat / (np.sqrt(v_w_hat) + self.epsilon)

        self.m_b = self.beta1 * self.m_b + (1 - self.beta1) * db
        self.v_b = self.beta2 * self.v_b + (1- self.beta2) * (db ** 2)

        m_b_hat = self.m_b / (1 - self.beta1 ** self.t)
        v_b_hat = self.v_b / (1 - self.beta2 ** self.t)

        b_new = b - self.lr * m_b_hat / (np.sqrt(v_b_hat) + self.epsilon)

        return w_new, b_new


def get_optimizer(name, **kwargs):
    name = name.lower()

    if name == "sgd":
        return SGD(**kwargs)
    elif name == "momentum":
        return Momentum(**kwargs)
    elif name =="nesterov":
        return Nesterov(**kwargs)
    elif name == "adagrad":
        return AdaGrad(**kwargs)
    elif name == "rmsprop":
        return RMSProp(**kwargs)
    elif name == "adam":
        return Adam(**kwargs)
    else:
        raise ValueError(f"Unknown optimizer: {name}. Available: sgd, momentum, nestrov, adagrad, rmsprop, adam")


if __name__ == "__main__":
    w, b = 1.0, 2.0
    dw, db = 0.5, -0.3
    
    print("=" * 50)
    print("TESTING ALL OPTIMIZERS")
    print("=" * 50)
    print(f"Initial: w={w}, b={b}\n")
    
    optimizers = [
        SGD(learning_rate=0.01),
        Momentum(learning_rate=0.01, alpha=0.9),
        Nesterov(learning_rate=0.01, alpha=0.9),
        AdaGrad(learning_rate=0.01),
        RMSProp(learning_rate=0.01, rho=0.9),
        Adam(learning_rate=0.001)
    ]
    
    for opt in optimizers:
        w_test, b_test = w, b
        for _ in range(5):
            w_test, b_test = opt.update(w_test, b_test, dw, db)
        print(f"{opt.name:10} -> w={w_test:.4f}, b={b_test:.4f}")