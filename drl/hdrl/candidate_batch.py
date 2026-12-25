"""Vectorized CSIT-only candidate scoring for the calibrated strict-ZF baselines.

Each row represents one (sorted group, compression vector, common share).
Only the selected action goes through the simulator's actual decoding path.
"""
import numpy as np
from .semantic_accuracy import sinr_to_db


def waterfill(gain, budget):
    """Water level is the minimum over the prefixes of sorted inverse gains."""
    inv = 1 / np.maximum(gain, 1e-30)
    ordered = np.sort(inv, axis=1)
    levels = (budget[:, None] + ordered.cumsum(1)) / np.arange(1, gain.shape[1]+1)
    return np.maximum(levels.min(1, keepdims=True) - inv, 0.)


class CandidateBatch:
    def __init__(self, env, ctx, groups, q, urgent):
        if not (env.calibrated and env.waterfill and not env.dyn.rzf_regularization):
            raise ValueError('Requires the calibrated strict-ZF model with water filling')
        self.env = env
        self.ctx = ctx
        self.groups = np.asarray(groups)
        self.q = q
        self.urgent = urgent
        self.cost = env.p.load(env.rho_grid)
        self.corr2 = ctx['corr']**2
        h = ctx['h'][self.groups]
        self.error = (1-self.corr2) * ctx['g0'][self.groups] / env.M
        zf = np.linalg.inv(h.conj()).transpose(0,2,1)
        self.zf = zf / np.maximum(np.linalg.norm(zf,axis=2,keepdims=True),1e-30)
        self.gain = abs((h.conj() @ self.zf.transpose(0,2,1)).diagonal(axis1=1,axis2=2))**2
        mrt = ctx['mrt'][self.groups]
        weighted = np.sqrt(ctx['g0'][self.groups])[...,None] * mrt
        beams = np.concatenate([weighted.sum(1,keepdims=True),mrt.sum(1,keepdims=True),mrt],axis=1)
        beams /= np.maximum(np.linalg.norm(beams,axis=2,keepdims=True),1e-30)
        self.common_gain = self.corr2 * abs(h.conj() @ beams.transpose(0,2,1))**2

    def precise_private(self, ids, budget):
        """Replicate the simulator's bisection and matrix operations for tied priorities."""
        gain = self.gain[ids]
        inv = 1 / np.maximum(gain,1e-30)
        lo = np.zeros_like(budget)
        hi = inv.max(1) + budget
        for _ in range(64):
            mu = (lo+hi)*.5
            low = np.maximum(mu[:,None]-inv,0).sum(1) < budget
            lo, hi = np.where(low,mu,lo), np.where(low,hi,mu)
        powers = np.maximum((.5*(lo+hi))[:,None]-inv,0)
        powers *= (budget/powers.sum(1))[:,None]
        groups = self.groups[ids]
        rows = np.arange(len(ids))[:,None]
        beams = np.zeros((len(ids),self.env.K+1,self.env.M),complex)
        beams[rows,groups+1] = np.sqrt(powers)[:,:,None]*self.zf[ids]
        predicted = self.ctx['corr']*self.ctx['h']
        gains = abs(predicted.conj() @ beams.transpose(0,2,1))**2
        private_power = (abs(beams[:,1:])**2).sum(2).sum(1)
        return gains[rows,groups,groups+1]/(1+self.error[ids]*private_power[:,None])

    def rates(self, group_ids, lv, pc, precise=False):
        env = self.env
        groups = self.groups[group_ids]
        q = self.q[groups]
        urgent = self.urgent[groups]
        tx = env.p.P_max - env.p.p0*self.cost[lv].sum(1)
        if np.any(tx <= 0):
            raise ValueError('Insufficient power for encoding')
        gain = self.gain[group_ids]
        error = self.error[group_ids]
        private_budget = tx*(1-pc)
        signal = self.corr2 * gain * waterfill(gain, private_budget)
        # ZF nulls the other scheduled users on predicted CSI.
        private_sinr = signal / (1 + error * private_budget[:,None])
        if precise:
            private_sinr = self.precise_private(group_ids, private_budget)
        interference = 1 + error * tx[:,None] + signal
        candidates = self.common_gain[group_ids] / interference[:,:,None]
        winner = candidates.min(axis=1).argmax(axis=1)
        common_sinr = candidates[np.arange(len(pc)),:,winner] * (tx*pc)[:,None]
        private = env.p.B_hz * np.log2(1+private_sinr)
        budget = env.p.B_hz * np.log2(1+common_sinr.min(1))
        unit = env.rho_grid[lv] * env.task_sem_bits / env.dyn.slot_s
        complete = np.floor(private/unit + 1e-9)
        common = np.zeros_like(private)
        tied = np.zeros(len(pc), dtype=bool)
        active = np.flatnonzero(budget > 0)
        while active.size:
            count = complete[active]
            gap = (count+1)*unit[active] - private[active] - common[active]
            eligible = (count < q[active]) & (gap <= budget[active,None])
            priority = q[active] - count + 2*np.maximum(urgent[active]-count,0)
            scores = np.where(eligible, priority/gap, -1)
            users = scores.argmax(1)
            best = scores.max(1,keepdims=True)
            tied[active] |= (eligible & (scores >= best*(1-1e-10))).sum(1) > 1
            kept = np.flatnonzero(eligible.any(1))
            active = active[kept]
            users = users[kept]
            delta = gap[kept,users]
            common[active,users] += delta
            budget[active] -= delta
            complete[active,users] += 1
        refund = (pc>0) & ~common.any(1)
        if refund.any():
            g = gain[refund]
            amount = tx[refund]
            private_sinr[refund] = self.corr2*g*waterfill(g,amount)/(1+error[refund]*amount[:,None])
            private[refund] = env.p.B_hz*np.log2(1+private_sinr[refund])
            complete[refund] = np.floor(private[refund]/unit[refund]+1e-9)
            common_sinr[refund] = 0
        served = np.minimum(complete, q)
        return served, private, common, private_sinr, common_sinr, tied

    def score(self, ids, lv, pc):
        served, _, common, ps, cs, tied = self.rates(ids,lv,pc)
        env = self.env
        rho = env.rho_grid[lv]
        if tied.any():
            exact = self.rates(ids[tied],lv[tied],pc[tied],precise=True)
            served[tied], _, common[tied], ps[tied], cs[tied], _ = exact
        private = np.maximum(served*rho*env.task_sem_bits/env.dyn.slot_s-common,0)
        accuracy = env.split_quality(rho,sinr_to_db(ps),sinr_to_db(cs),private,common)
        return served, served*accuracy

    def heuristic(self, powers, risk, last):
        env = self.env
        ids = np.repeat(np.arange(len(self.groups)),len(powers))
        pc = np.tile(powers,len(self.groups))
        groups = self.groups[ids]
        _, private, *_ = self.rates(ids,np.zeros_like(groups),pc)
        limit = private*env.dyn.slot_s/(env.task_sem_bits*np.maximum(self.q[groups],1))
        lv = np.maximum(0,np.searchsorted(env.rho_grid,limit,side='right')-1)
        served, weighted = self.score(ids,lv,pc)
        count = np.zeros((len(ids),env.K))
        count[np.arange(len(ids))[:,None],groups] = served
        left = (self.q-count).astype(int)
        score = weighted.sum(1) - env.dyn.backlog_penalty*left.sum(1)
        if not last:
            score -= env.dyn.drop_penalty*(np.maximum(self.urgent-count,0).sum(1)+risk[left].sum(1))
        index = score.argmax()
        levels = np.full(env.K,len(env.rho_grid)-1,dtype=int)
        levels[groups[index]] = lv[index]
        return dict(set_idx=tuple(groups[index]),rho=levels,p_c=float(pc[index]))

    def maxweight(self, levels, powers, weights, outer, rounds):
        ids = np.repeat(np.arange(len(self.groups)),len(powers))
        pc = np.tile(powers,len(self.groups))
        groups = self.groups[ids]
        counts = dict(enum=0,rho=0,final=0,rho_accepts=0)
        for step in range(outer+1):
            served, weighted = self.score(ids,levels[groups],pc)
            scores = (weights[groups]*weighted).sum(1)
            index = scores.argmax()
            best = scores[index]
            group = groups[index]
            if step == outer:
                counts['final'] += len(ids)
                break
            counts['enum'] += len(ids)
            # An inactive user's level affects neither power nor service.
            options = np.arange(len(self.env.rho_grid))
            for _ in range(rounds):
                improved = False
                for col,user in enumerate(group):
                    trial = np.tile(levels[group],(len(options),1))
                    trial[:,col] = options
                    _, quality = self.score(np.full(len(options),ids[index]),trial,
                                            np.full(len(options),pc[index]))
                    values = (quality*weights[group]).sum(1)
                    choice = values.argmax()
                    counts['rho'] += len(options)
                    if values[choice] > best + 1e-15:
                        levels[user] = choice
                        best = values[choice]
                        improved = True
                        counts['rho_accepts'] += 1
                if not improved:
                    break
        tasks = np.zeros(self.env.K)
        tasks[group] = served[index]
        levels = levels.copy()
        levels[np.setdiff1d(np.arange(self.env.K),group)] = len(self.env.rho_grid)-1
        return tuple(group), levels, float(pc[index]), dict(served=tasks), counts
