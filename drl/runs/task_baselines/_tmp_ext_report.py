import json
for n in (24,48):
    d=json.load(open(f'results/task_baseline_recommended_{n}ep.json',encoding='utf-8'))['final']
    print('====',n,'====')
    for r in d['comparison']:
        print(f"{r['policy']:28s} comp={r['completed_tasks']} drop={r['pooled_drop_ratio']:.4f} wcr={r['accuracy_weighted_completion_rate']:.4f} rew={r['mean_reward_per_episode']:.4f}+-{r['std_reward_per_episode']:.4f} worst={r['mean_worst_user_drop_ratio']:.4f} maxworst={r['max_worst_user_drop_ratio']:.4f} feas={r['feasible_steps']}/{r['steps_measured']}")
    a=d['urgency_aware_grid_action_stats']; print('action mean:',{k:(v if not isinstance(v,list) else [round(x,4) for x in v]) for k,v in a['mean'].items()}); print('action std:',{k:(v if not isinstance(v,list) else [round(x,4) for x in v]) for k,v in a['std'].items()}); print('alpha sum',sum(a['mean']['mean_alpha']),'beta sum',sum(a['mean']['mean_beta']))
    cmp=d['drl_p3_comparison']; print('DRL avail',cmp['available'],'common',cmp.get('n_common_episodes')); print('heur_pooled',cmp.get('heur_pooled'))
    for k,v in cmp.get('paired',{}).items():
        print(f"  {k:34s} diff_epavg={v['diff_vs_3seed_episode_avg_mean']:+.5f}+-{v['diff_vs_3seed_episode_avg_std']:.5f} wins={v['heur_wins_vs_3seed_avg']}/{cmp['n_common_episodes']} t={v['paired_t_vs_3seed_avg']:+.2f} | heur_minus_drl_seedmean={v['heur_minus_drl_seed_mean']:+.5f}+-{v['heur_minus_drl_seed_std_across_seeds']:.5f}")
    if n==24:
        print('first24 comparison',[(r['policy'],round(r['pooled_drop_ratio'],4),round(r['pooled_accuracy_weighted_completion_rate'],4),round(r['mean_reward_per_episode'],3)) for r in d['comparison_first24']])
