"""Shared operational constraints: master relaxation and exact scheduling."""
import time
import numpy as np
import gurobipy as gp
from gurobipy import GRB
from .risk import risk_epigraph


def model(name, seed=0, log=None):
    m=gp.Model(name)
    m.Params.OutputFlag=int(log is not None)
    m.Params.LogToConsole=0
    if log: m.Params.LogFile=str(log)
    m.Params.Seed=seed
    m.Params.MIPGap=0
    m.Params.MIPGapAbs=1e-7
    m.Params.FeasibilityTol=1e-8
    m.Params.IntFeasTol=1e-8
    return m


def flights(c, winds=None):
    # Revised experiments provide one audited u/v/E tensor per instance.
    # Never recompute or re-screen those wind scenarios in the solver.
    if winds is None and all(key in c for key in ('flight_u','flight_v','flight_E')):
        return (np.asarray(c['flight_u'], dtype=float),
                np.asarray(c['flight_v'], dtype=float),
                np.asarray(c['flight_E'], dtype=bool))
    winds=np.asarray(c['winds'] if winds is None else winds,float)
    delta=np.asarray(c['customers'])[None,:,:]-np.asarray(c['centers'])[:,None,:]
    distance=1000*np.linalg.norm(delta,axis=2)
    heading=np.arctan2(delta[...,1],delta[...,0])
    speed=np.linalg.norm(winds,axis=1)[:,None,None]
    angle=np.arctan2(winds[:,1],winds[:,0])[:,None,None]-heading
    cross=speed**2*np.sin(angle)**2
    out_rad=c['airspeed']**2-cross
    ret_rad=c.get('empty_airspeed',c['airspeed'])**2-cross
    plus=np.sqrt(np.maximum(0,out_rad))+speed*np.cos(angle)
    minus=np.sqrt(np.maximum(0,ret_rad))-speed*np.cos(angle)
    with np.errstate(divide='ignore',invalid='ignore'):
        u=distance[None]/plus/60; v=distance[None]/minus/60
    eligible=((out_rad>=0)&(ret_rad>=0)&(plus>0)&(minus>0)&np.isfinite(u+v)
              &(u+v<=min(c['horizon'],c['endurance']))
              &(speed<=c.get('wind_limit',float('inf'))))
    return np.where(eligible,u,0),np.where(eligible,v,0),eligible


def first_stage(m,c):
    I,J,V=len(c['centers']),len(c['customers']),len(c['truck_volume'])
    y=m.addVars(I,V,vtype=GRB.BINARY,name='Y')
    z=m.addVars(I,J,vtype=GRB.BINARY,name='Z')
    x=[gp.quicksum(y[i,a] for a in range(V)) for i in range(I)]
    m.addConstrs(x[i]<=1 for i in range(I))
    m.addConstrs(gp.quicksum(y[i,a] for i in range(I))<=1 for a in range(V))
    m.addConstrs(gp.quicksum(z[i,j] for i in range(I))<=1 for j in range(J))
    for i in range(I):
        for j in range(J):
            m.addConstr(z[i,j]<=x[i])
            if np.linalg.norm(np.asarray(c['centers'][i])-c['customers'][j])>c.get('service_radius',float('inf')):
                m.addConstr(z[i,j]==0)
        for demand,capacity in [('volume','truck_volume'),('weight','truck_weight')]:
            m.addConstr(gp.quicksum(c[demand][j]*z[i,j] for j in range(J))<=gp.quicksum(c[capacity][a]*y[i,a] for a in range(V)))
    truck=gp.quicksum((c['truck_fixed']+c['truck_per_min']*c['truck_minutes'][i])*y[i,a] for i in range(I) for a in range(V))
    unassigned=gp.quicksum(c['unassigned'][j]*(1-gp.quicksum(z[i,j] for i in range(I))) for j in range(J))
    return y,z,truck+unassigned


def center(m,c,i,jobs,u,v,eligible,commit,exact,prefix):
    """Shared selective-service relaxation; exact=True adds path/time constraints.

    commit maps jobs to either first-stage Z variables or fixed ones.
    Duration and clique restrictions apply to execution, never commitment.
    """
    T=c['horizon']; jobs=tuple(jobs)
    s=m.addVars(jobs,lb=0,ub=1,vtype=GRB.BINARY if exact else GRB.CONTINUOUS,name=prefix+'_s')
    dur={j:float(u[i,j]+v[i,j]) for j in jobs}
    for j in jobs:
        m.addConstr(s[j]<=commit[j])
        if not eligible[i,j]: m.addConstr(s[j]==0)
    m.addConstr(gp.quicksum(dur[j]*s[j] for j in jobs)<=T)
    # All maximal cliques of this duration-threshold graph, on execution only.
    ordered=sorted(jobs,key=lambda j:(dur[j],j)); candidates=[]
    for index,j in enumerate(ordered):
        clique=frozenset([j]+[h for h in ordered[index+1:] if dur[j]+dur[h]>T+1e-9])
        if len(clique)>1: candidates.append(clique)
    for clique in candidates:
        if not any(clique<other for other in candidates):
            m.addConstr(gp.quicksum(s[j] for j in clique)<=1)
    fly=gp.quicksum(c['drone_per_min']*dur[j]*s[j] for j in jobs)
    cancel=gp.quicksum(c['cancellation'][j]*(commit[j]-s[j]) for j in jobs)
    if not exact:
        lower=gp.quicksum(c['late'][j]*max(0,float(u[i,j])-c['window_close'][j])*s[j] for j in jobs)
        return fly+cancel+lower,s,None
    a=m.addVars(jobs,lb=0,name=prefix+'_A')
    early=m.addVars(jobs,lb=0,name=prefix+'_early')
    late=m.addVars(jobs,lb=0,name=prefix+'_late')
    active=m.addVar(vtype=GRB.BINARY,name=prefix+'_active')
    nodes=(-1,)+jobs
    h=m.addVars([(j,k) for j in nodes for k in nodes if j!=k],vtype=GRB.BINARY,name=prefix+'_H')
    m.addConstr(active<=gp.quicksum(s[j] for j in jobs))
    m.addConstr(gp.quicksum(h[-1,j] for j in jobs)==active)
    m.addConstr(gp.quicksum(h[j,-1] for j in jobs)==active)
    for j in jobs:
        m.addConstr(s[j]<=active)
        m.addConstr(gp.quicksum(h[j,k] for k in nodes if j!=k)==s[j])
        m.addConstr(gp.quicksum(h[k,j] for k in nodes if j!=k)==s[j])
        m.addConstr(a[j]+dur[j]*s[j]<=T*s[j])
        m.addConstr(early[j]>=c['window_open'][j]*s[j]-a[j]-float(u[i,j])*s[j])
        m.addConstr(late[j]>=a[j]+float(u[i,j])*s[j]-c['window_close'][j]*s[j])
        for k in jobs:
            if j!=k: m.addConstr(a[k]>=a[j]+dur[j]*s[j]-T*(1-h[j,k]))
    penalty=gp.quicksum(c['early'][j]*early[j]+c['late'][j]*late[j] for j in jobs)
    return fly+cancel+penalty,s,(fly,penalty,cancel)


def risk_value(q,c,method,settings):
    with model('fixed_risk') as m:
        m.setObjective(risk_epigraph(m,q,c['probabilities'],c['winds'],method,**settings))
        m.optimize()
        if m.Status!=GRB.OPTIMAL: raise RuntimeError('Risk LP not optimal')
        return float(m.ObjVal)


def policy_value(c,p):
    truck=sum((c['truck_fixed']+c['truck_per_min']*c['truck_minutes'][i])*sum(row) for i,row in enumerate(p['y']))
    unassigned=sum(c['unassigned'][j]*(1-sum(row[j] for row in p['z'])) for j in range(len(c['customers'])))
    return truck+unassigned


def read_policy(y,z,c):
    return dict(y=[[int(y[i,a].X>.5) for a in range(len(c['truck_volume']))] for i in range(len(c['centers']))],
                z=[[int(z[i,j].X>.5) for j in range(len(c['customers']))] for i in range(len(c['centers']))])


def monolithic(c,method,settings,limit=120,seed=0):
    start=time.perf_counter(); u,v,e=flights(c)
    with model('allow_drop_monolithic',seed) as m:
        y,z,first=first_stage(m,c); q=[]
        for w in range(len(c['winds'])):
            terms=[]
            for i in range(len(c['centers'])):
                terms.append(center(m,c,i,range(len(c['customers'])),u[w],v[w],e[w],
                                    {j:z[i,j] for j in range(len(c['customers']))},True,f'{w}_{i}')[0])
            q.append(gp.quicksum(terms))
        m.setObjective(first+risk_epigraph(m,q,c['probabilities'],c['winds'],method,**settings))
        m.Params.TimeLimit=max(.001,limit-(time.perf_counter()-start)); m.optimize()
        return dict(status=int(m.Status),objective=float(m.ObjVal) if m.SolCount else None,
                    bound=float(m.ObjBound),gap=float(m.MIPGap) if m.SolCount else None,
                    runtime=time.perf_counter()-start,
                    policy=read_policy(y,z,c) if m.SolCount else None)
