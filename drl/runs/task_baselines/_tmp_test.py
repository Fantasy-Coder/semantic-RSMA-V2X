import sys,time,json
sys.path.insert(0,'.'); sys.path.insert(0,'scripts')
import task_baselines as tb
cfg=tb.load_cfg()
lam=5.0
env=tb.make_env(cfg,lam)
print('acc',tb.accuracy_snapshot(env)['source'])
specs=tb.fixed_policy_specs(cfg)
specs.append(('urgency_rule',tb.make_rule_factory(cfg['rule_scan_default']),{}))
specs.append(('urgency_aware_grid',tb.make_mpc_factory(cfg['urgency_aware_grid']),{}))
specs.append(('rho_greedy',tb.make_rho_greedy_factory(cfg['rho_greedy']),{}))
specs.append(('myopic_rate_grid',tb.make_mpc_factory(cfg['myopic_rate_grid'],objective='sum_rate'),{}))
specs.append(('random',tb.make_random_factory(),{}))
for name,f,pcfg in specs:
    t=time.time(); out=tb.rollout(env,[0],f,name,keep_rows=True,policy_config=pcfg); dt=time.time()-t
    s=out['summary']
    print(f"{name:28s} dt={dt:.2f}s drop={s['pooled_drop_ratio']:.4f} wcr={s['pooled_accuracy_weighted_completion_rate']:.4f} comp={s['total_completed_tasks']} rew={s['mean_reward_per_episode']:.3f} stats={out['episodes'][0].get('policy_stats')}",flush=True)
