"""Train the NN flier by imitating MPC with DAgger.

    python racing/train_imitation.py

Iteration 0: the MPC flies (beta = 1) and we record (features, MPC action).
Iteration k: the NETWORK flies with probability 1 - beta_k, the MPC still labels every state.
After each iteration, retrain on everything collected so far.
Training courses: seeds 100+ (the benchmark tests on seeds 0-9), nominal physics only.
"""
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")   # one thread per worker process
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from learned import POLICY_PATH, Net, N_FEATURES, load_policy  # noqa: E402

BETAS = [1.0, 0.5, 0.25, 0.0, 0.0]
EPISODES_PER_ITER = 64
A_MAX_CHOICES = [2, 3, 4, 5, 6, 7, 8]


def _collect(spec):
    sys.path.insert(0, HERE)
    torch.set_num_threads(1)
    from bench import run_episode
    from controllers import InnerLoop, MPCOuter
    from learned import NNOuter
    mass = InnerLoop().mass
    policy = load_policy() if spec["use_policy"] else None
    r = run_episode("NN", "nominal", spec["seed"], spec["a_max"], outer=NNOuter(mass, policy),
                    expert=MPCOuter(mass), beta=spec["beta"])
    X = np.array([l[0] for l in r["labels"]], dtype=np.float32)
    Y = np.array([l[1] for l in r["labels"]], dtype=np.float32)
    return X, Y, r["success"]


def train(X, Y, epochs=60, lr=1e-3):
    torch.manual_seed(0)
    net = Net()
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y)
    net.x_mu.copy_(Xt.mean(0))
    net.x_sd.copy_(Xt.std(0) + 1e-6)
    net.y_mu.copy_(Yt.mean(0))
    net.y_sd.copy_(Yt.std(0) + 1e-6)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    n = len(Xt)
    idx = torch.randperm(n)
    val, tr = idx[: n // 10], idx[n // 10:]
    for ep in range(epochs):
        perm = tr[torch.randperm(len(tr))]
        for i in range(0, len(perm), 512):
            b = perm[i:i + 512]
            loss = (((net(Xt[b]) - Yt[b]) / net.y_sd) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        vloss = float(((net(Xt[val]) - Yt[val]) ** 2).mean().sqrt())
    return net, vloss


if __name__ == "__main__":
    t0 = time.time()
    os.makedirs(os.path.dirname(POLICY_PATH), exist_ok=True)
    rng = np.random.default_rng(0)
    X_all, Y_all = np.zeros((0, N_FEATURES), np.float32), np.zeros((0, 3), np.float32)
    seed = 100
    for it, beta in enumerate(BETAS):
        specs = []
        for _ in range(EPISODES_PER_ITER):
            specs.append(dict(seed=seed, a_max=float(rng.choice(A_MAX_CHOICES)), beta=beta,
                              use_policy=it > 0))
            seed += 1
        with Pool(8) as pool:
            out = pool.map(_collect, specs)
        X_all = np.concatenate([X_all] + [o[0] for o in out])
        Y_all = np.concatenate([Y_all] + [o[1] for o in out])
        flown_ok = np.mean([o[2] for o in out])
        net, vloss = train(X_all, Y_all)
        torch.save(net.state_dict(), POLICY_PATH)
        print(f"iter {it} beta={beta}: {len(X_all)} samples, episodes succeeded {100*flown_ok:.0f}% "
              f"(flown {'by MPC' if beta == 1 else f'{100*(1-beta):.0f}% by NN'}), "
              f"val RMSE {vloss:.3f} m/s^2, {time.time() - t0:.0f} s", flush=True)
    print(f"saved {POLICY_PATH}")
