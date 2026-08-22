#!/usr/bin/env python3
"""
rl_reasoner_v2.py — authoritative tensor-grounded KG reasoner (Paper 2).
PROVENANCE: successor to rl_kg_reasoner_pro_old.py (the 5-dataset results
version); adds, against the paper's open items:
  TODO-RL-A  MINERVA and MultiHopKG baselines in the SAME environment
  TODO-RL-B  multi-seed evaluation (mean ± std) built into the runner
  TODO-RL-C  grounding ablation via a model-agnostic GroundingInterface
             (TensorCP / ComplEx / TuckER / random — one flag)
  TODO-RL-D  gap-closing training: action dropout (MultiHopKG), entropy
             annealing, validation-gated curriculum with mixed-length queries
  TODO-RL-D1 calibrated dense heuristic (temperature/Platt on val triples)
  TODO-RL-E  per-hop-length success breakdown emitted as a formal table
Outputs keep the results schema: rl_stats_{tag}.json / rl_eval_{tag}.json.
"""
from __future__ import annotations
import argparse, dataclasses, json, math, random, time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:                      # torch-free mode: env/eval logic only
    torch = None

# ──────────────────────────────────────────────────────────────────────────────
# Configs (centralised per the consistency plan)
# ──────────────────────────────────────────────────────────────────────────────
@dataclasses.dataclass
class EnvConfig:
    max_steps: int = 5
    success_reward: float = 10.0
    step_penalty: float = -0.1
    wrong_path_penalty: float = -1.0
    heuristic_weight: float = 0.3
    dense_reward_scale: float = 0.1

@dataclasses.dataclass
class TrainConfig:
    episodes: int = 3000
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ppo_epochs: int = 10
    batch_size: int = 64
    entropy_coef_start: float = 0.02          # annealed → entropy_coef_end
    entropy_coef_end: float = 0.002
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    rollout: int = 2048
    action_dropout: float = 0.15              # MultiHopKG-style, train only
    curriculum: Tuple[int, ...] = (2, 3, 4, 5)
    promote_on_val: float = 0.25              # promotion gate uses VALIDATION
    mixed_query_frac: float = 0.3             # fraction of random-length
                                              # queries mixed into every level

# ──────────────────────────────────────────────────────────────────────────────
# Grounding interface — any Paper-1 model (or 'random') grounds the reasoner.
# Standard API: .ent(i)->vec, .rel(j)->vec, .score(h,r,t)->float
# ──────────────────────────────────────────────────────────────────────────────
class GroundingInterface:
    def __init__(self, ent_emb: np.ndarray, rel_emb: np.ndarray,
                 score_fn=None, name: str = "custom"):
        self.E, self.R, self.name = ent_emb.astype(np.float32), rel_emb.astype(np.float32), name
        self._score = score_fn or (lambda h, r, t:
            float(np.sum(self.E[h] * self.R[r] * self.E[t])))   # trilinear default
    @property
    def dim(self): return self.E.shape[1]
    def ent(self, i): return self.E[i]
    def rel(self, j): return self.R[j % self.R.shape[0]]
    def score(self, h, r, t): return self._score(h, r % self.R.shape[0], t)

    @staticmethod
    def from_kg_model(model, name: str) -> "GroundingInterface":
        """Wrap a Paper-1 model exposing ent_emb/rel_emb (or ent_head) + score()."""
        def grab(*names):
            for n in names:
                if hasattr(model, n):
                    w = getattr(model, n)
                    return (w.weight if hasattr(w, "weight") else w).detach().cpu().numpy()
            raise AttributeError(f"model lacks {names}")
        E = grab("ent_emb", "ent_head", "entity_embedding")
        R = grab("rel_emb", "relation_embedding")
        sf = None
        if hasattr(model, "score"):
            def sf(h, r, t):
                with torch.no_grad():
                    return float(model.score(torch.tensor([h]), torch.tensor([r]),
                                             torch.tensor([t])).item())
        return GroundingInterface(E, R, sf, name)

    @staticmethod
    def random(n_ent, n_rel, dim, seed=0) -> "GroundingInterface":
        g = np.random.default_rng(seed)
        return GroundingInterface(g.normal(0, .5, (n_ent, dim)),
                                  g.normal(0, .5, (n_rel, dim)), name="random")

class HeuristicCalibrator:
    """TODO-RL-D1: fit T,b so sigmoid((s-b)/T) separates val positives from
    sampled negatives; the calibrated probability is the dense reward."""
    def __init__(self): self.T, self.b = 1.0, 0.0
    def fit(self, grounding, val_triples, n_ent, n_neg=4, seed=0):
        rng = random.Random(seed)
        pos = [grounding.score(h, r, t) for h, r, t in val_triples]
        neg = [grounding.score(h, r, rng.randrange(n_ent))
               for h, r, _ in val_triples for _ in range(n_neg)]
        s = np.array(pos + neg); y = np.array([1]*len(pos) + [0]*len(neg))
        self.b = float(np.median(s))
        spread = float(np.std(s)) or 1.0
        best = (1e9, 1.0)
        for T in np.geomspace(spread/8, spread*8, 25):        # 1-D NLL search
            p = 1/(1+np.exp(-(s-self.b)/T)); p = np.clip(p, 1e-6, 1-1e-6)
            nll = -np.mean(y*np.log(p) + (1-y)*np.log(1-p))
            if nll < best[0]: best = (nll, float(T))
        self.T = best[1]; return self
    def prob(self, s): return 1/(1+math.exp(-(s-self.b)/self.T))

# ──────────────────────────────────────────────────────────────────────────────
# Environment (binary edges; masks; deterministic transitions)
# ──────────────────────────────────────────────────────────────────────────────
class KGEnv:
    def __init__(self, triples: List[Tuple[int,int,int]], n_ent: int, n_rel: int,
                 grounding: GroundingInterface, cfg: EnvConfig,
                 calibrator: Optional[HeuristicCalibrator] = None):
        self.cfg, self.g, self.cal = cfg, grounding, calibrator
        self.n_ent, self.n_rel = n_ent, n_rel
        self.adj: Dict[int, Dict[int, List[int]]] = defaultdict(lambda: defaultdict(list))
        for h, r, t in triples:
            self.adj[h][r].append(t)
            self.adj[t][r + n_rel].append(h)                  # inverse edges
        self.n_actions = 2 * n_rel
        self.state_dim = 3 * grounding.dim + cfg.max_steps

    def reset(self, query):        # query = (head, rel, target, gold_len)
        self.h, self.r, self.target, _ = query
        self.cur, self.step_i = self.h, 0
        return self._obs()

    def _obs(self):
        one = np.zeros(self.cfg.max_steps, np.float32); one[min(self.step_i, self.cfg.max_steps-1)] = 1
        return np.concatenate([self.g.ent(self.h), self.g.rel(self.r),
                               self.g.ent(self.cur), one])

    def mask(self):
        m = np.zeros(self.n_actions, np.float32)
        for a in self.adj[self.cur]: m[a] = 1
        return m

    def heuristic(self):
        s = self.g.score(self.cur, self.r, self.target)
        return self.cal.prob(s) if self.cal else s

    def step(self, a: int):
        self.step_i += 1
        if a not in self.adj[self.cur]:
            return self._obs(), self.cfg.wrong_path_penalty, self.step_i >= self.cfg.max_steps, {}
        self.cur = random.choice(self.adj[self.cur][a])
        r = self.cfg.step_penalty + self.cfg.heuristic_weight * self.cfg.dense_reward_scale * self.heuristic()
        done = False
        if self.cur == self.target:
            r += self.cfg.success_reward; done = True
        elif self.step_i >= self.cfg.max_steps:
            done = True
        return self._obs(), r, done, {"success": self.cur == self.target}

# ──────────────────────────────────────────────────────────────────────────────
# Query sampling: BFS gold paths; validation split held out by query
# ──────────────────────────────────────────────────────────────────────────────
def sample_queries(env: KGEnv, n: int, length: Optional[int], rng: random.Random):
    out = []
    heads = list(env.adj.keys())
    for _ in range(n * 20):
        if len(out) >= n: break
        h = rng.choice(heads)
        # random walk of the requested length to a reachable target
        cur, L = h, length or rng.randint(1, env.cfg.max_steps)
        rel0 = None
        for i in range(L):
            if not env.adj[cur]: break
            a = rng.choice(list(env.adj[cur]))
            if i == 0: rel0 = a % env.n_rel
            cur = rng.choice(env.adj[cur][a])
        if cur != h and rel0 is not None:
            out.append((h, rel0, cur, L))
    return out

# ──────────────────────────────────────────────────────────────────────────────
# Agents: shared actor-critic net; PPO (ours), MINERVA, MultiHopKG baselines
# ──────────────────────────────────────────────────────────────────────────────
if torch is not None:
    class PolicyNet(nn.Module):
        def __init__(self, sdim, n_actions, hidden=256):
            super().__init__()
            self.body = nn.Sequential(nn.Linear(sdim, hidden), nn.ReLU(),
                                      nn.Linear(hidden, hidden), nn.ReLU())
            self.pi, self.v = nn.Linear(hidden, n_actions), nn.Linear(hidden, 1)
        def forward(self, s, mask):
            z = self.body(s)
            logits = self.pi(z).masked_fill(mask < .5, -1e9)
            return logits, self.v(z).squeeze(-1)

def _act(net, obs, mask, dropout=0.0, greedy=False):
    s = torch.as_tensor(obs)[None]; m = torch.as_tensor(mask)[None]
    if dropout > 0:                                            # MultiHopKG trick
        drop = (torch.rand_like(m) < dropout) & (m > .5)
        if (m - drop.float()).sum() > 0: m = m * (~drop).float()
    logits, v = net(s, m)
    dist = torch.distributions.Categorical(logits=logits)
    a = logits.argmax(-1) if greedy else dist.sample()
    return int(a), float(dist.log_prob(a)), float(v), dist.entropy().item()

def train_agent(env, queries_train, queries_val, cfg: TrainConfig,
                algo: str = "ppo", seed: int = 0, log_every: int = 500):
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    rng = random.Random(seed)
    net = PolicyNet(env.state_dim, env.n_actions)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    level, stats = 0, {"success": [], "level": []}
    buf: List[tuple] = []
    for ep in range(cfg.episodes):
        ent_coef = cfg.entropy_coef_start + (cfg.entropy_coef_end -
                    cfg.entropy_coef_start) * ep / max(1, cfg.episodes-1)
        # validation-gated curriculum with mixed-length queries (TODO-RL-D)
        if rng.random() < cfg.mixed_query_frac:
            q = rng.choice(queries_train)
        else:
            L = cfg.curriculum[level]
            pool = [x for x in queries_train if x[3] <= L] or queries_train
            q = rng.choice(pool)
        obs = env.reset(q); done = False; traj = []; succ = False
        while not done:
            mask = env.mask()
            if mask.sum() == 0: break
            a, lp, v, _ = _act(net, obs, mask,
                               dropout=cfg.action_dropout if algo != "minerva" else 0.0)
            nobs, r, done, info = env.step(a)
            traj.append((obs, mask, a, lp, v, r)); obs = nobs
            succ = info.get("success", False) or succ
        stats["success"].append(int(succ)); stats["level"].append(level)
        # GAE + returns
        rs = [t[5] for t in traj]; vs = [t[4] for t in traj] + [0.0]
        adv, g = [], 0.0
        for i in reversed(range(len(traj))):
            delta = rs[i] + cfg.gamma * vs[i+1] - vs[i]
            g = delta + cfg.gamma * cfg.gae_lambda * g; adv.append(g)
        adv = adv[::-1]
        rets = [a + v for a, v in zip(adv, vs[:-1])]
        buf += [(t[0], t[1], t[2], t[3], A, R) for t, A, R in zip(traj, adv, rets)]
        if len(buf) >= cfg.rollout:
            _update(net, opt, buf, cfg, ent_coef, algo); buf = []
        # curriculum promotion on VALIDATION success (not training success)
        if ep and ep % 250 == 0 and level < len(cfg.curriculum)-1:
            vsucc, _ = evaluate(env, net, queries_val[:50], greedy=True)
            if vsucc["success_rate"] >= cfg.promote_on_val: level += 1
        if ep and ep % log_every == 0:
            print(f"  [{algo} s{seed}] ep {ep} last100 "
                  f"{np.mean(stats['success'][-100:]):.2f} lvl {level}")
    return net, stats

def _update(net, opt, buf, cfg, ent_coef, algo):
    S = torch.as_tensor(np.array([b[0] for b in buf]))
    M = torch.as_tensor(np.array([b[1] for b in buf]))
    A = torch.as_tensor([b[2] for b in buf])
    LP = torch.as_tensor([b[3] for b in buf])
    ADV = torch.as_tensor([b[4] for b in buf], dtype=torch.float32)
    RET = torch.as_tensor([b[5] for b in buf], dtype=torch.float32)
    ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
    epochs = cfg.ppo_epochs if algo == "ppo" else 1          # baselines: REINFORCE
    for _ in range(epochs):
        idx = torch.randperm(len(buf))
        for k in range(0, len(buf), cfg.batch_size):
            j = idx[k:k+cfg.batch_size]
            logits, v = net(S[j], M[j])
            dist = torch.distributions.Categorical(logits=logits)
            lp = dist.log_prob(A[j])
            if algo == "ppo":
                ratio = (lp - LP[j]).exp()
                pl = -torch.min(ratio * ADV[j],
                                ratio.clamp(1-cfg.clip_eps, 1+cfg.clip_eps) * ADV[j]).mean()
            else:                                             # MINERVA / MultiHopKG
                pl = -(lp * ADV[j]).mean()
            loss = pl + cfg.value_coef * F.mse_loss(v, RET[j]) - ent_coef * dist.entropy().mean()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
            opt.step()

# ──────────────────────────────────────────────────────────────────────────────
# Evaluation: held-out success + per-hop-length breakdown (TODO-RL-E)
# ──────────────────────────────────────────────────────────────────────────────
def evaluate(env, net, queries, greedy=True):
    succ, rew, plen = [], [], []
    by_len = defaultdict(lambda: [0, 0])
    for q in queries:
        obs = env.reset(q); done = False; R = 0.0; s = False
        while not done:
            mask = env.mask()
            if mask.sum() == 0: break
            if net is None:                      # random-policy smoke mode
                a = int(np.random.choice(np.flatnonzero(mask)))
            else:
                a, *_ = _act(net, obs, mask, greedy=greedy)
            obs, r, done, info = env.step(a); R += r
            s = info.get("success", False) or s
        succ.append(int(s)); rew.append(R); plen.append(env.step_i)
        by_len[q[3]][0] += int(s); by_len[q[3]][1] += 1
    table = {L: {"success": c, "total": n, "rate": round(c/n, 3)}
             for L, (c, n) in sorted(by_len.items())}
    return ({"success_rate": float(np.mean(succ)) if succ else 0.0,
             "avg_reward": float(np.mean(rew)) if rew else 0.0,
             "avg_path_len": float(np.mean(plen)) if plen else 0.0}, table)

# ──────────────────────────────────────────────────────────────────────────────
# Runner: seeds × algos × groundings → JSON, mean ± std (TODO-RL-A/B/C)
# ──────────────────────────────────────────────────────────────────────────────
def run(triples, n_ent, n_rel, groundings: Dict[str, GroundingInterface],
        tag: str, seeds=(0, 1, 2), episodes=3000, out_dir="results_rl",
        algos=("ppo", "minerva", "multihopkg")):
    Path(out_dir).mkdir(exist_ok=True)
    ecfg = EnvConfig(); rng = random.Random(0)
    summary = {}
    for gname, g in groundings.items():
        cal = HeuristicCalibrator().fit(g, triples[:500], n_ent)
        env = KGEnv(triples, n_ent, n_rel, g, ecfg, cal)
        q_all = sample_queries(env, 1400, None, rng)
        q_train, q_val, q_test = q_all[:1000], q_all[1000:1200], q_all[1200:1400]
        for algo in algos:
            cfg = TrainConfig(episodes=episodes,
                              action_dropout=0.15 if algo != "minerva" else 0.0)
            per_seed = []
            for s in seeds:
                net, stats = train_agent(env, q_train, q_val, cfg, algo, seed=s)
                ev, table = evaluate(env, net, q_test)
                per_seed.append(ev)
                json.dump({"train": {"last100": float(np.mean(stats["success"][-100:]))},
                           "eval": ev, "per_hop": table},
                          open(f"{out_dir}/rl_eval_{tag}_{gname}_{algo}_s{s}.json", "w"), indent=1)
            agg = {k: (float(np.mean([e[k] for e in per_seed])),
                       float(np.std([e[k] for e in per_seed]))) for k in per_seed[0]}
            summary[f"{gname}/{algo}"] = agg
            print(f"[{tag}] {gname:10s} {algo:11s} "
                  f"success {agg['success_rate'][0]:.3f} ± {agg['success_rate'][1]:.3f}")
    json.dump(summary, open(f"{out_dir}/rl_summary_{tag}.json", "w"), indent=1)
    return summary

# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny CPU self-test (needs torch)")
    ap.add_argument("--smoke-env", action="store_true",
                    help="torch-free test of env/calibration/eval logic")
    a = ap.parse_args()
    if a.smoke_env:
        rng = random.Random(0)
        n_ent, n_rel = 30, 4
        triples = list({(rng.randrange(n_ent), rng.randrange(n_rel),
                         rng.randrange(n_ent)) for _ in range(160)})
        g = GroundingInterface.random(n_ent, n_rel, 16)
        cal = HeuristicCalibrator().fit(g, triples[:100], n_ent)
        env = KGEnv(triples, n_ent, n_rel, g, EnvConfig(), cal)
        qs = sample_queries(env, 300, None, rng)
        assert len(qs) >= 200, len(qs)
        ev, table = evaluate(env, None, qs[:150])
        print("calibrator T,b:", round(cal.T, 3), round(cal.b, 3))
        print("random-policy eval:", ev)
        print("per-hop table:", table)
        assert 0 <= ev["success_rate"] <= 1 and table, "eval sanity"
        obs = env.reset(qs[0]); assert obs.shape[0] == env.state_dim
        print("ENV SMOKE OK")
        raise SystemExit(0)
    if a.smoke:
        rng = random.Random(0)
        n_ent, n_rel = 30, 4
        triples = list({(rng.randrange(n_ent), rng.randrange(n_rel),
                         rng.randrange(n_ent)) for _ in range(160)})
        gs = {"random": GroundingInterface.random(n_ent, n_rel, 16)}
        run(triples, n_ent, n_rel, gs, tag="smoke",
            seeds=(0,), episodes=200, algos=("ppo", "minerva"))
        print("SMOKE OK")
