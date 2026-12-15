"""Lazy-constraint strengthened LBBD-BB for the unified allow-cancellation model."""
from __future__ import annotations

import math
import time
import gurobipy as gp
from gurobipy import GRB

from .common import model, flights, first_stage, center, read_policy
from .strengthened import schedule
from .risk import risk_epigraph


def solve(c, method, settings, limit=3600, seed=0, log=None):
    """Use the strengthened master from outer-loop LBBD and lazy center subset cuts.

    Exact integer scheduling is performed for every MIPSOL incumbent.  A proved
    center-cost lower bound produces a valid monotone subset cut; an optimal
    subproblem supplies its exact value.  Thus cancellation remains feasible
    and no old hard-service/old-wind constraint is introduced.
    """
    started = time.perf_counter()
    I, J, V, K = len(c['centers']), len(c['customers']), len(c['truck_volume']), len(c['winds'])
    u, v, eligible = flights(c)
    cache, added = {}, {}
    stats = dict(callback_incumbents=0, subproblems=0, cache_hits=0, logic_cuts=0)
    trace = []
    with model('strengthened_bb_allow_drop_' + method, seed, log) as m:
        m.Params.LazyConstraints = 1
        m.Params.TimeLimit = limit
        y, z, first = first_stage(m, c)
        theta = m.addVars(K, I, lb=0, name='theta')
        q = m.addVars(K, lb=0, name='q')
        for w in range(K):
            for i in range(I):
                relaxed, _, _ = center(m, c, i, range(J), u[w], v[w], eligible[w],
                                        {j: z[i, j] for j in range(J)}, False, f'relax_{w}_{i}')
                m.addConstr(theta[w, i] >= relaxed)
            m.addConstr(q[w] >= gp.quicksum(theta[w, i] for i in range(I)))
        m.setObjective(first + risk_epigraph(m, q, c['probabilities'], c['winds'], method, **settings))

        def callback(cb_model, where):
            if where != GRB.Callback.MIPSOL:
                return
            stats['callback_incumbents'] += 1
            now = time.perf_counter()
            cuts = 0
            for w in range(K):
                for i in range(I):
                    jobs = tuple(j for j in range(J) if cb_model.cbGetSolution(z[i, j]) > 0.5)
                    if not jobs:
                        continue
                    key = (w, i, jobs)
                    if key in cache and cache[key]['status'] == GRB.OPTIMAL:
                        stats['cache_hits'] += 1
                        result = cache[key]
                    else:
                        left = limit - (time.perf_counter() - started)
                        result = schedule(c, i, jobs, u[w], v[w], eligible[w],
                                          min(60., max(0., left)), seed)
                        stats['subproblems'] += 1
                        old = cache.get(key)
                        if old:
                            result['lower'] = max(result['lower'], old['lower'])
                        cache[key] = result
                    theta_value = cb_model.cbGetSolution(theta[w, i])
                    lower = result['lower']
                    if lower > theta_value + 1e-7 and lower > added.get(key, -1.) + 1e-8:
                        active = gp.quicksum(z[i, j] for j in jobs)
                        cb_model.cbLazy(theta[w, i] >= lower * (active - len(jobs) + 1))
                        added[key] = lower
                        stats['logic_cuts'] += 1
                        cuts += 1
            trace.append(dict(callback=stats['callback_incumbents'], seconds=now-started, cuts=cuts))

        m.optimize(callback)
        if not m.SolCount:
            raise RuntimeError(f'LBBD-BB found no incumbent; Gurobi status={m.Status}')
        policy = read_policy(y, z, c)
        return dict(status=int(m.Status), objective=float(m.ObjVal), bound=float(m.ObjBound),
                    gap=float(m.MIPGap), runtime=time.perf_counter()-started, policy=policy,
                    convergence=trace, **stats)
