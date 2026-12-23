import json,numpy as np,os
p='results/task_baseline_heldout48_95_48ep.json'; d=json.load(open(p,encoding='utf-8')); f=d['final']
print('size',os.path.getsize(p),'accuracy',f['accuracy']['source'],f['accuracy']['fallback'],'n_eps',len(f['episode_indices']),'range',f['episode_indices'][0],f['episode_indices'][-1])
for name in ('urgency_aware_grid','rho_greedy_pc080_mrt','fixed_pc080_mrt_rho025','myopic_rate_grid','fixed_pc020_mix050_rho025'):
 eps=f['policies'][name]['episodes']; s=f['policies'][name]['summary']
 v={k:np.array([e[k] for e in eps],dtype=float) for k in ('reward','accuracy_weighted_completion_rate','drop_ratio','worst_user_drop_ratio','completed_tasks')}
 print(f"{name:28s} n={len(eps)} completed={s['total_completed_tasks']} arrived={s['total_arrived_tasks']} dropped={s['total_dropped_tasks']} pooled_drop={s['pooled_drop_ratio']:.4f} pooled_wcr={s['pooled_accuracy_weighted_completion_rate']:.4f} reward={v['reward'].mean():.4f}+-{v['reward'].std(ddof=1):.4f} ep_wcr={v['accuracy_weighted_completion_rate'].mean():.4f}+-{v['accuracy_weighted_completion_rate'].std(ddof=1):.4f} ep_drop={v['drop_ratio'].mean():.4f}+-{v['drop_ratio'].std(ddof=1):.4f} worst={v['worst_user_drop_ratio'].mean():.4f}+-{v['worst_user_drop_ratio'].std(ddof=1):.4f} maxworst={s['max_worst_user_drop_ratio']:.4f} completed/ep={v['completed_tasks'].mean():.1f}+-{v['completed_tasks'].std(ddof=1):.1f} feasible={sum(e['feasible_steps'] for e in eps)}/{sum(e['steps_measured'] for e in eps)}")
a=f['urgency_aware_grid_action_stats']; print('ACTION MEAN', {k:(v if not isinstance(v,list) else [round(x,4) for x in v]) for k,v in a['mean'].items()}); print('ACTION STD', {k:(v if not isinstance(v,list) else [round(x,4) for x in v]) for k,v in a['std'].items()}); print('alpha sum',sum(a['mean']['mean_alpha']),'beta sum',sum(a['mean']['mean_beta']),'per_ep',len(a['per_episode']),len(f['urgency_aware_grid_per_episode']))
# compare 0-47 reference from prior file
prev=f.get('prior_0_47_reference',{}).get('comparison',[]); cur={r['policy']:r for r in f['comparison']}; print('DELTA heldout - prior0_47:')
for r in prev:
 c=cur[r['policy']]; print(f"{r['policy']:28s} d_reward={c['mean_reward_per_episode']-r['mean_reward_per_episode']:+.4f} d_drop={c['pooled_drop_ratio']-r['pooled_drop_ratio']:+.4f} d_wcr={c['accuracy_weighted_completion_rate']-r['accuracy_weighted_completion_rate']:+.4f}")
