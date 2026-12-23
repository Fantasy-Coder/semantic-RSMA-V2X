import json
d=json.load(open('results/task_baseline_recommended.json',encoding='utf-8'))
f=d['final']; print('acc',f['accuracy']['source'],f['accuracy']['fallback'],f['accuracy_changed_during_final'])
for r in f['comparison']:
 print(f"{r['policy']:28s} n={r['n_episodes']:2d} arr={r['arrived_tasks']} comp={r['completed_tasks']} drop={r['dropped_tasks']} dr={r['pooled_drop_ratio']:.4f} cr={r['completion_rate']:.4f} wcr={r['accuracy_weighted_completion_rate']:.4f} meanA={r['mean_accuracy_completed']:.4f} wd={r['mean_worst_user_drop_ratio']:.4f} rew={r['mean_reward_per_episode']:.3f} feas={r['feasible_steps']}/{r['steps_measured']} infeas={r['infeasible_steps']} t={r['mean_elapsed_s_per_episode']:.3f}")
print('\nSCA stats:')
p=f['policies']['myopic_rate_sca']; print(p['config']); print(p['description'])
for e in p['episodes']:
 st=e.get('policy_stats',{}); print('ep',e['episode_idx'],'drop',round(e['drop_ratio'],4),'wcr',round(e['accuracy_weighted_completion_rate'],4),'meanA',round(e['mean_accuracy_completed'],4),'rew',round(e['reward'],3),'st', {k:v for k,v in st.items() if k not in ('rho_levels','stops')})
print('grid ep0 stats',f['policies']['urgency_aware_grid']['episodes'][0].get('policy_stats'))
print('tuned rule cfg',f['policies']['urgency_rule_tuned']['config'])
print('grid config',f['policies']['urgency_aware_grid']['config'])
print('search best',d['heuristic_search']['best_config_name'],d['heuristic_search']['best_summary']['pooled_accuracy_weighted_completion_rate'])
