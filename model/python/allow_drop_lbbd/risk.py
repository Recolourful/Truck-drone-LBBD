"""Common finite-support mean-CVaR epigraph for original and transport DRO."""
import numpy as np
import gurobipy as gp
from gurobipy import GRB


def risk_epigraph(m,q,probabilities,winds,method,rho,epsilon,gamma,psi,radius):
    K=len(q)
    if method=='ro':
        t=m.addVar(lb=0)
        m.addConstrs(t>=q[k] for k in range(K))
        return t
    eta=m.addVar(lb=0)
    excess=m.addVars(K,lb=0)
    m.addConstrs(excess[k]>=q[k]-eta for k in range(K))
    loss=[(1-rho)*q[k]+rho/(1-epsilon)*excess[k] for k in range(K)]
    if method=='nominal':
        return rho*eta+gp.quicksum(probabilities[k]*loss[k] for k in range(K))
    lam=m.addVar(lb=0)
    if method=='wasserstein':
        distance=np.linalg.norm(np.asarray(winds)[:,None]-np.asarray(winds)[None,:],axis=2)
        h=m.addVars(K,lb=-GRB.INFINITY)
        m.addConstrs(h[n]>=loss[k]-lam*distance[n,k] for n in range(K) for k in range(K))
        return rho*eta+radius*lam+gp.quicksum(probabilities[n]*h[n] for n in range(K))
    if method not in ('p1','p2'): raise ValueError(method)
    nu=m.addVar(lb=-GRB.INFINITY)
    a,b=m.addVars(K,lb=0),m.addVars(K,lb=0)
    m.addConstrs(lam>=a[k]+b[k] for k in range(K))
    if method=='p1':
        m.addConstrs(nu>=loss[k]-a[k]+b[k] for k in range(K))
        return rho*eta+gamma*lam+nu+gp.quicksum(probabilities[k]*(a[k]-b[k]) for k in range(K))
    c,d=m.addVars(K,lb=0),m.addVars(K,lb=0)
    m.addConstrs(nu>=loss[k]-a[k]+b[k]-c[k]+d[k] for k in range(K))
    return rho*eta+gamma*lam+nu+gp.quicksum(probabilities[k]*(a[k]-b[k]+c[k]-d[k])+psi*(c[k]+d[k]) for k in range(K))
