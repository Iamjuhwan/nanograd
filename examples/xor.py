import sys
sys.path.insert(0, '..')

from nanograd import Value
from nn import MLP
from sgd import Adam

X = [[0,0],[0,1],[1,0],[1,1]]
y = [0,    1,    1,    0   ]   # XOR

model = MLP(2, [8, 8, 1], activations=['tanh','tanh','sigmoid'])
opt   = Adam(model.parameters(), lr=0.01)

for epoch in range(1000):
    total_loss = Value(0.0)
    for xi, yi in zip(X, y):
        pred = model([Value(v) for v in xi])
        loss = (pred - yi)**2
        total_loss = total_loss + loss

    opt.zero_grad()
    total_loss.backward()
    opt.step()

    if epoch % 100 == 0:
        print(f"epoch {epoch:4d}  loss={total_loss.data:.4f}")

print("\nPredictions:")
for xi, yi in zip(X, y):
    p = model([Value(v) for v in xi])
    print(f"  {xi} -> {p.data:.3f}  (true={yi})")