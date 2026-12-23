import sys,time
sys.path.insert(0,'.'); sys.path.insert(0,'scripts')
import numpy as np
import task_baselines as tb
from hdrl.common import evaluate, build_W, semantic_solver
cfg=tb.load_cfg(); env=tb.make_env(cfg,8.0); ctx=env.make_episode(0)
pol=tb.make_myopic_sca_factory()(env)
for t in range(20):
    act=pol(ctx)
    if t<3 or t==19:
        st=pol.stats
        print('slot',t,'sca',round(st['sum_c_sca'][-1],1),'proj',round(st['sum_c_proj'][-1],1),'pc',round(act['p_c'],3),'beta',np.round(act['beta'],3),'mix',np.round(act['mix'],2),'rho',act['rho'])
    r,info,ctx,done=env.step_ctx(ctx,**act)
    if t<3 or t==19:
        print('   env sum c',round(float(info['c_mbps'].sum()),1),'served',info['served_tasks'],'served_vec',info['served_tasks_vec'].astype(int).tolist(),'q_end',info['queue_total_tasks'])
print('total reward',sum([]) )
