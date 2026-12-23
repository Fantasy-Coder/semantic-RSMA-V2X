import sys,time
sys.path.insert(0,'.')
import numpy as np
from hdrl.task_env import TaskDynamicEnv
from hdrl.expert import _lineage, starts_for
from hdrl.common import build_params
env=TaskDynamicEnv.for_evaluation()
ctx=env.make_episode(0)
p=build_params(env.spec)
rho0=np.full(env.K,0.25)
t=time.time(); c=starts_for(ctx["g0"],ctx["h"],rho0,p,env.spec); print("starts",time.time()-t)
t=time.time(); b,stop=_lineage(ctx["h"],rho0,c[1][1],p,env.spec); dt=time.time()-t
print("lineage dt",dt,"keys",None if b is None else {k:(np.shape(v) if hasattr(v,'__len__') else v) for k,v in b.items()})
print("stop",stop)
if b is not None:
 print("value",b["value"],"rho",b["rho"])
