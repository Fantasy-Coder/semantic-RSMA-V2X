import sys
sys.path.insert(0,'.')
import numpy as np
from hdrl.task_env import TaskDynamicEnv
from hdrl.common import build_W, evaluate, semantic_solver
env=TaskDynamicEnv.for_evaluation(); ctx=env.make_episode(0); K=env.K
beta=np.full(K,1/8); alpha=np.full(K,1/8)
for pc in (.2,.5,.8,.95):
 for mx in (0,.5,1.):
  rho=np.full(K,.25); Pc=semantic_solver.pcomp_b(env.p,rho,0.,.25); W=build_W(ctx["mrt"],ctx["rzf"],pc,beta,alpha,np.full(K,mx),env.p.P_max-Pc)
  ev=evaluate(ctx["h"],W,rho,env.p,env.spec); c=np.maximum(ev['c'],0)/1e6
  print(f"pc{pc} mix{mx}: c={np.round(c,1)} cap_tasks={np.floor(c/5+1e-9).astype(int)} sum={c.sum():.1f} a={np.round(ev['a']/1e6,1)}")
