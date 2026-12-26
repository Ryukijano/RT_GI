"""Shared light model. A room's bounced light = W (3 x d matrix, one per room and frame) times phi (d features of the point being shaded).
branch(state) -> W : runs once per room; it is told what the simulator knows
trunk(point)  -> phi : runs per pixel; shared by every room."""

import torch, torch.nn as nn

S_W1, S_W2, S_H, S_FR, S_WALL, S_FLOOR, S_CEIL, S_LAMP, S_PERSON = 0, 1, 2, 3, 4, 7, 10, 13, 41


def lum(x):
    return x @ x.new_tensor([0.2126, 0.7152, 0.0722])


def demod(kd, f0):
    fa = f0 + (1 - f0) / 21
    return kd.clamp(min=0.05) + f0.clamp(min=0.02) * lum(fa)[..., None]


def scale(s):
    """Light level of a room from its lamps alone: total emitted power, spread over the shell."""
    P = torch.expm1(s[:, S_LAMP : S_LAMP + 28].view(-1, 4, 7)[..., 4:] * 4)
    return P.mean(-1).sum(1) * 0.004 + 1e-4


def point_features(r, s, octaves=3, person=True):
    """Trunk input from a record r (N x 24) and its room's state s (N x S)."""
    p, n, wo, rough = r[:, 0:3], r[:, 4:7], r[:, 8:11], r[:, 7:8]
    w1, w2, h = s[:, 0:1] + 1, s[:, 1:2] + 1, s[:, 2:3] + 2.7
    x, y, z = p[:, 0:1], p[:, 1:2], p[:, 2:3]
    q = torch.cat([x / w1, 2 * y / h - 1, z / w2 / 2 + 0.5], 1)
    a = torch.cat([(x - w1) / 5, z / 5], 1)
    f = [q.clamp(-4, 6) / 2, a, n, wo, rough, r[:, 16:19]]
    rd = 2 * (wo * n).sum(1, keepdim=True) * n - wo
    f.append(rd * (1 - rough))
    u = torch.cat([q[:, :2] * 0.5, a, q[:, 2:] * 0.5], 1)
    for k in range(octaves):
        f += [torch.sin(torch.pi * 2**k * u), torch.cos(torch.pi * 2**k * u)]
    if person:
        on = s[:, S_PERSON : S_PERSON + 1]
        dx, dz = x - s[:, S_PERSON + 1 : S_PERSON + 2] * 5, z - s[:, S_PERSON + 2 : S_PERSON + 3] * 5
        d2 = dx * dx + dz * dz
        f += [on * torch.exp(-d2 * g) for g in (4.0, 1.0, 0.25, 0.06)] + [
            on * dx * torch.exp(-d2 * 0.5),
            on * dz * torch.exp(-d2 * 0.5),
        ]
    return torch.cat(f, 1)


def mlp(i, w, h, o):
    L = [nn.Linear(i, w), nn.LeakyReLU(0.01)]
    [L.extend([nn.Linear(w, w), nn.LeakyReLU(0.01)]) for _ in range(h - 1)]
    return nn.Sequential(*L, nn.Linear(w, o))


class LightModel(nn.Module):
    def __init__(self, ns=46, d=32, width=64, hidden=2, bw=256, bh=3, octaves=3, person=True):
        super().__init__()
        self.d, self.oct, self.person = d, octaves, person
        nin = point_features(torch.zeros(1, 24), torch.zeros(1, ns), octaves, person).shape[1]
        self.nin = nin
        self.trunk = mlp(nin, width, hidden, d)
        self.branch = mlp(ns, bw, bh, 3 * d)
        self.register_buffer("mu", torch.zeros(ns))
        self.register_buffer("sd", torch.ones(ns))

    def room(self, state):
        return self.branch((state - self.mu) / self.sd).view(-1, 3, self.d) * 0.3

    def phi(self, rec, s):
        return self.trunk(point_features(rec, s, self.oct, self.person))

    def forward(self, rec, state, W=None):
        w = rec[:, 3].long()
        W = self.room(state) if W is None else W
        return (W[w] @ self.phi(rec, state[w])[..., None])[..., 0]  # bounced light / (demod * room scale)


def target(rec, state):
    w = rec[:, 3].long()
    return rec[:, 20:23] / (demod(rec[:, 12:15], rec[:, 16:19]) * scale(state)[w, None])
