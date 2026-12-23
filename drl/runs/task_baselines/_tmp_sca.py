import sys,time
sys.path.insert(0,'.'); sys.path.insert(0,'scripts')
import task_baselines as tb
cfg=tb.load_cfg(); env=tb.make_env(cfg,8.0)
t=time.time(); out=tb.rollout(env,[0],tb.make_myopic_sca_factory(),'myopic_rate_sca',keep_rows=True,policy_config={}); dt=time.time()-t
s=out['summary']; print('dt',dt,'drop',s['pooled_drop_ratio'],'wcr',s['pooled_accuracy_weighted_completion_rate'],'rew',s['mean_reward_per_episode'],'comp',s['total_completed_tasks'])
e=out['episodes'][0]; st=e['policy_stats']; print({k:(v if not isinstance(v,dict) else v) for k,v in st.items() if k not in ('sum_c_sca','sum_c_proj','rho_levels','stops')}); print('sumc sca range',st['sum_c_sca']['min'],st['sum_c_sca']['max'],'proj',st['sum_c_proj']['min'],st['sum_c_proj']['max']); print('stops',st['stops']); print('rho_levels',st['rho_levels'][:2])
