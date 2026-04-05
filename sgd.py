import math


class SGD:
    def __init__(self, params, lr=0.01, momentum=0.0, weight_decay=0.0):
        self.params       = params
        self.lr           = lr
        self.momentum     = momentum
        self.weight_decay = weight_decay
        self.velocity     = [0.0] * len(params)

    def step(self):
        for i, p in enumerate(self.params):
            grad = p.grad + self.weight_decay * p.data
            self.velocity[i] = self.momentum * self.velocity[i] + grad
            p.data -= self.lr * self.velocity[i]

    def zero_grad(self):
        for p in self.params: p.grad = 0.0


class Adam:
    def __init__(self, params, lr=0.001, betas=(0.9, 0.999),
                 eps=1e-8, weight_decay=0.0):
        self.params       = params
        self.lr           = lr
        self.b1, self.b2  = betas
        self.eps          = eps
        self.weight_decay = weight_decay
        self.m  = [0.0] * len(params)   # 1st moment
        self.v  = [0.0] * len(params)   # 2nd moment
        self.t  = 0                      # timestep

    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            grad = p.grad + self.weight_decay * p.data
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * grad
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * grad**2
            m_hat = self.m[i] / (1 - self.b1**self.t)
            v_hat = self.v[i] / (1 - self.b2**self.t)
            p.data -= self.lr * m_hat / (math.sqrt(v_hat) + self.eps)

    def zero_grad(self):
        for p in self.params: p.grad = 0.0