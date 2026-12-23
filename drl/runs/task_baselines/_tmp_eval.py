import sys,time
sys.path.insert(0,'.')
import numpy as np
from hdrl.task_env import TaskDynamicEnv
from hdrl.common import build_W, evaluate
env=TaskDynamicEnv.for_evaluation()
ctx=env.make_episode(0)
K=env.K; M=env.M
p_c, beta, alpha, mix=0.2,np.full(K,1/8),np.full(K,1/8),np.full(K,.5)
# time evaluate
from hdrl.common import semantic_solver
rho=np.full(K,.25)
Pcomp=semantic_solver.pcomp_b(env.p,rho,0.,.25); Ptx=env.p.P_max-Pcomp
W=build_W(ctx["mrt"],ctx["rzf"],p_c,beta,alpha,mix,Ptx)
t=time.time()
for _ in range(1000): ev=evaluate(ctx["h"],W,rho,env.p,env.spec)
print("eval us",(time.time()-t)*1000)
print({k:(np.round(v,3).tolist() if hasattr(v,'__len__') else v) for k,v in ev.items() if k in ('c','feasible','sum_c_mbps','r_p','a','power_ok','a_feasible','feasible')})
# grid rho/pc/mix effect for mean sum c and tasks
for pc in (.2,.4,.6,.8,.95):
 for mx in (0,.5,1.):
  for lv,rv in enumerate((.25,.30,.40,.55,.70,.85,1.0)):
   rho=np.full(K,rv); Pc=semantic_solver.pcomp_b(env.p,rho,0.,.25); W=build_W(ctx["mrt"],ctx["rzf"],pc,beta,alpha,np.full(K,mx),env.p.P_max-Pc)
   ev=evaluate(ctx["h"],W,rho,env.p,env.spec)
   c=np.maximum(ev['c'],0)/1e6
   tasks=np.floor(c*0.005/25000+1e-9)
   print(f"pc{pc} mix{mx} lv{lv} rho{rv}: sumc{ev['sum_c_mbps']:.1f} meanA? cmean {c.mean():.1f} tasks {tasks.sum():.0f} feas {ev['feasible']}")
