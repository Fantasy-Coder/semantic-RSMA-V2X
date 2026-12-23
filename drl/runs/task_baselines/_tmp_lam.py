import sys,time
sys.path.insert(0,'.'); sys.path.insert(0,'scripts')
import task_baselines as tb
cfg=tb.load_cfg()
for lam in (5.0,6.0,8.0,10.0):
 env=tb.make_env(cfg,lam)
 specs=[('fixed_pc080_mrt_rho025',tb.make_fixed_factory(pc=.8,mix=0,rho_level=0),{}),
        ('fixed_pc020_mix050_rho025',tb.make_fixed_factory(),{}),
        ('urgency_rule',tb.make_rule_factory(cfg['rule_scan_default']),{}),
        ('urgency_aware_grid',tb.make_mpc_factory(cfg['urgency_aware_grid']),{})]
 for name,f,pcfg in specs:
    out=tb.rollout(env,[0],f,name,keep_rows=False,policy_config=pcfg); s=out['summary']
    print(f"lam={lam:g} {name:28s} drop={s['pooled_drop_ratio']:.4f} wcr={s['pooled_accuracy_weighted_completion_rate']:.4f} comp={s['total_completed_tasks']} arr={s['total_arrived_tasks']} rew={s['mean_reward_per_episode']:.3f}",flush=True)
