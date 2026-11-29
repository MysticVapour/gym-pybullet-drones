"""Stage 4: a neural-network outer loop trained by imitating the MPC (DAgger).

Input features (all relative, so the network never sees absolute course coordinates):
  - reference position minus current position at 8 look-ahead times (0 ... 1.0 s)
  - reference velocity minus current velocity at 4 look-ahead times
  - reference acceleration at 3 look-ahead times
  - current velocity, and the previous commanded acceleration (stands in for MPC's lag state)
Output: commanded acceleration u (m/s^2), turned into a force F = m (u + g z) like the MPC.
"""
import os

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
POLICY_PATH = os.path.join(HERE, "logs", "nn_policy.pt")
G = 9.8
LOOK_P = np.array([0.0, 0.08, 0.16, 0.24, 0.4, 0.6, 0.8, 1.0])
LOOK_V = np.array([0.0, 0.16, 0.4, 0.8])
LOOK_A = np.array([0.0, 0.16, 0.4])


def features(t, state, traj, last_u):
    r, _, _, _ = traj.sample(t + LOOK_P)
    _, rv, _, _ = traj.sample(t + LOOK_V)
    _, _, ra, _ = traj.sample(t + LOOK_A)
    return np.concatenate([(r - state["pos"]).ravel(), (rv - state["vel"]).ravel(), ra.ravel(),
                           state["vel"], last_u]).astype(np.float32)


N_FEATURES = 3 * (len(LOOK_P) + len(LOOK_V) + len(LOOK_A)) + 6


class Net(nn.Module):
    def __init__(self, n_in=N_FEATURES, hidden=256):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                                  nn.ReLU(), nn.Linear(hidden, 3))
        self.register_buffer("x_mu", torch.zeros(n_in))
        self.register_buffer("x_sd", torch.ones(n_in))
        self.register_buffer("y_mu", torch.zeros(3))
        self.register_buffer("y_sd", torch.ones(3))

    def forward(self, x):
        return self.body((x - self.x_mu) / self.x_sd) * self.y_sd + self.y_mu


def load_policy(path=POLICY_PATH):
    net = Net()
    net.load_state_dict(torch.load(path, weights_only=True))
    net.eval()
    return net


class NNOuter:
    name = "NN"

    def __init__(self, mass, policy):
        torch.set_num_threads(1)
        self.mass, self.policy = mass, policy
        self.last_u = np.zeros(3)
        self.last_features = None

    def force(self, t, state, traj, dt):
        x = features(t, state, traj, self.last_u)
        self.last_features = x
        if self.policy is None:
            u = np.zeros(3)                       # untrained: hover (only used when expert flies)
        else:
            with torch.no_grad():
                u = self.policy(torch.from_numpy(x)[None])[0].numpy().astype(float)
        self.last_u = u
        return self.mass * (u + np.array([0, 0, G])), 0.0
