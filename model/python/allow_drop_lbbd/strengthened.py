"""Exact outer-loop LBBD with valid partial-recourse bounds and global budget."""
import time
import math
import gurobipy as gp
from gurobipy import GRB
from .common import model,flights,first_stage,center,risk_value,read_policy,policy_value
from .risk import risk_epigraph


def schedule(c,i,jobs,u,v,e,limit=60,seed=0):
    """Feasible upper bound and proven lower bound; cancel-all is the fallback."""
    jobs=tuple(jobs); cancel=sum(c['cancellation'][j] for j in jobs)
    fallback=dict(lower=0.,upper=cancel,status=GRB.TIME_LIMIT,served=[],
                  components=[0.,0.,cancel],runtime=0.)
    if not jobs: return dict(lower=0.,upper=0.,status=GRB.OPTIMAL,served=[],components=[0.,0.,0.],runtime=0.)
    if limit<=.001: return fallback
    start=time.perf_counter()
    with model('center_schedule',seed) as m:
        cost,s,parts=center(m,c,i,jobs,u,v,e,{j:1 for j in jobs},True,'fixed')
        m.setObjective(cost)
        for j in jobs: s[j].Start=0
        m.Params.TimeLimit=max(.001,limit-(time.perf_counter()-start))
        m.optimize()
        fallback.update(lower=max(0.,float(m.ObjBound)) if math.isfinite(m.ObjBound) else 0.,
                        status=int(m.Status),runtime=time.perf_counter()-start)
        if m.SolCount and m.ObjVal<=cancel+1e-7:
            fallback.update(upper=float(m.ObjVal),served=[j for j in jobs if s[j].X>.5],
                            components=[float(p.getValue()) for p in parts])
        return fallback


def solve(c,method,settings,limit=3600,seed=0,log=None,progress=None,
          initial=None, known_wind=False):
    started=time.perf_counter(); remaining=lambda:limit-(time.perf_counter()-started)
    I,J,V,K=len(c['centers']),len(c['customers']),len(c['truck_volume']),len(c['winds'])
    if known_wind and (K!=1 or any(a<b for a,b in zip(c['cancellation'],c['unassigned']))):
        raise ValueError('Known-wind tightening requires a single scenario and cancellation costs at least as high as unassigned costs.')
    u,v,e=flights(c)
    best_policy=dict(y=[[0]*V for _ in range(I)],z=[[0]*J for _ in range(I)])
    upper=sum(c['unassigned']); lower=0.; best_q=[0.]*K
    if initial is not None:
        upper,lower=initial['objective'],initial['bound']
        best_policy,best_q=initial['policy'],initial['q']
    cache={}; added={}; stats=dict(iterations=0,subproblems=0,cache_hits=0,logic_cuts=0)
    trace=[]
    with model('strengthened_allow_drop_'+method,seed,log) as m:
        y,z,first=first_stage(m,c)
        if initial is not None and not known_wind:
            for (i,a),var in y.items(): var.Start=best_policy['y'][i][a]
            for (i,j),var in z.items(): var.Start=best_policy['z'][i][j]
        if known_wind:
            # Removing a cancelled commitment preserves its schedule, frees
            # capacity and cannot increase a known scenario's objective.
            for (i,j),var in z.items():
                if not e[0,i,j]: var.UB=0
        theta=m.addVars(K,I,lb=0,name='theta')
        q=m.addVars(K,lb=0,name='q')
        for w in range(K):
            for i in range(I):
                if known_wind:
                    # Every committed mission can be taken to execute in an
                    # optimal deterministic policy. A singleton flight also
                    # bounds its unavoidable lateness.
                    m.addConstr(gp.quicksum((u[w,i,j]+v[w,i,j])*z[i,j] for j in range(J))<=c['horizon'])
                    relaxed=gp.quicksum(
                        (c['drone_per_min']*(u[w,i,j]+v[w,i,j])
                         +c['late'][j]*max(0.,u[w,i,j]-c['window_close'][j]))*z[i,j]
                        for j in range(J)
                    )
                else:
                    relaxed,_,_=center(m,c,i,range(J),u[w],v[w],e[w],{j:z[i,j] for j in range(J)},False,f'relax_{w}_{i}')
                m.addConstr(theta[w,i]>=relaxed)
            m.addConstr(q[w]>=gp.quicksum(theta[w,i] for i in range(I)))
        m.setObjective(first+risk_epigraph(m,q,c['probabilities'],c['winds'],method,**settings))
        while remaining()>.01 and upper-lower>1e-6:
            m.Params.TimeLimit=max(.001,min(60.,remaining())); m.optimize()
            if math.isfinite(m.ObjBound): lower=max(lower,float(m.ObjBound))
            if not m.SolCount: continue
            stats['iterations']+=1
            policy=read_policy(y,z,c)
            theta_at={(w,i):theta[w,i].X for w in range(K) for i in range(I)}
            q_upper=[0.]*K; new_cuts=0
            for w in range(K):
                for i in range(I):
                    jobs=tuple(j for j in range(J) if policy['z'][i][j])
                    key=(w,i,jobs)
                    if key in cache and cache[key]['status']==GRB.OPTIMAL:
                        stats['cache_hits']+=1; r=cache[key]
                    else:
                        r=schedule(c,i,jobs,u[w],v[w],e[w],min(60.,max(0.,remaining())),seed)
                        stats['subproblems']+=bool(jobs)
                        old=cache.get(key)
                        if old:
                            r['lower']=max(old['lower'],r['lower'])
                            if old['upper']<r['upper']:
                                for field in ['upper','served','components']: r[field]=old[field]
                        cache[key]=r
                    q_upper[w]+=r['upper']
                    # A proven lower bound on C(S) remains a valid monotone subset cut.
                    if jobs and r['lower']>theta_at[w,i]+1e-7 and r['lower']>added.get(key,-1)+1e-8:
                        m.addConstr(theta[w,i]>=r['lower']*(gp.quicksum(z[i,j] for j in jobs)-len(jobs)+1))
                        added[key]=r['lower']; new_cuts+=1
            candidate=policy_value(c,policy)+risk_value(q_upper,c,method,settings)
            if candidate<upper:
                upper=candidate; best_policy=policy; best_q=q_upper
            stats['logic_cuts']+=new_cuts
            trace.append(dict(iteration=stats['iterations'],lower=lower,upper=upper,
                              seconds=time.perf_counter()-started,new_cuts=new_cuts))
            if lower>upper+1e-5: raise RuntimeError(f'Invalid bounds: {lower}>{upper}')
            if progress:
                progress(dict(status='running',objective=upper,bound=lower,policy=best_policy,
                              q=best_q,runtime=time.perf_counter()-started,**stats))
        gap=max(0.,upper-lower)/max(abs(upper),1e-10)
        return dict(status=GRB.OPTIMAL if upper-lower<=1e-6 else GRB.TIME_LIMIT,
                    objective=upper,bound=min(lower,upper),gap=gap,policy=best_policy,q=best_q,
                    runtime=time.perf_counter()-started,convergence=trace,**stats)


def evaluate(c,policy,winds,limit=3600,seed=0):
    """Fixed first stage, independent scheduling per wind and center, bounded total time."""
    start=time.perf_counter(); u,v,e=flights(c,winds); first=policy_value(c,policy)
    records=[]
    for w in range(len(winds)):
        rs=[]
        for i in range(len(c['centers'])):
            jobs=[j for j,assigned in enumerate(policy['z'][i]) if assigned]
            rs.append(schedule(c,i,jobs,u[w],v[w],e[w],min(60.,max(0,limit-(time.perf_counter()-start))),seed))
        records.append(dict(upper=first+sum(r['upper'] for r in rs),
                            lower=first+sum(r['lower'] for r in rs),
                            optimal=all(r['status']==GRB.OPTIMAL for r in rs),
                            served=sum(len(r['served']) for r in rs),
                            cancelled=sum(map(sum,policy['z']))-sum(len(r['served']) for r in rs),
                            components=[sum(r['components'][k] for r in rs) for k in range(3)]))
    return dict(records=records,runtime=time.perf_counter()-start,
                all_optimal=all(r['optimal'] for r in records))
