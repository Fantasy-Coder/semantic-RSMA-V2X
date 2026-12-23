import json,time,os,sys
sys.path.insert(0,'.')
from hdrl.semantic_accuracy import DEFAULT_NEW_TABLE_PATH
f=json.load(open('results/task_baseline_recommended.json',encoding='utf-8'))
c=json.load(open('results/task_env_calibration.json',encoding='utf-8'))
fin=f['final']
p=fin['policies']['myopic_rate_sca']
sca_eps=[]
for e in p['episodes']:
    st=e.get('policy_stats',{})
    sca_eps.append({'episode_idx':e['episode_idx'],'drop_ratio':e['drop_ratio'],'accuracy_weighted_completion_rate':e['accuracy_weighted_completion_rate'],'completed_tasks':e['completed_tasks'],'dropped_tasks':e['dropped_tasks'],'worst_user_drop_ratio':e['worst_user_drop_ratio'],'reward':e['reward'],'sum_c_sca_mean_mbps':st.get('sum_c_sca',{}).get('mean'),'sum_c_W_eval_mean_mbps':st.get('sum_c_W_eval',{}).get('mean'),'sum_c_projected_mean_mbps':st.get('sum_c_proj',{}).get('mean'),'lineage_wall_s_mean':st.get('lineage_wall_s',{}).get('mean'),'slots':st.get('slots')})
out={
 'timestamp':time.strftime('%Y-%m-%d %H:%M:%S'),
 'accuracy':{
   'source_used_for_all_runs':fin['accuracy']['source'],
   'fallback':fin['accuracy']['fallback'],
   'path':fin['accuracy']['path'],
   'mtime':fin['accuracy']['mtime'],
   'new_table_path':DEFAULT_NEW_TABLE_PATH,
   'new_table_exists_at_summary_time':os.path.isfile(DEFAULT_NEW_TABLE_PATH),
   'note':'All calibration/search/final numbers were produced with the old-archive fallback. Script auto-detects the retrained table on rerun; if it lands after this summary, rerun --stage all.'},
 'recommended_lambda_tasks_per_slot_per_user':fin['recommended_lambda'],
 'recommended_arrival_Mbps_per_user':fin['recommended_lambda']*0.025/0.005,
 'recommendation_rule':(c.get('recommendation') or {}).get('rule'),
 'why':[
   'lambda=8: urgency_aware_grid heuristic has pooled drop 3.92% at final 12 episodes (2.90% on scan 4 episodes), inside the desired 2-10% band, while strongest fixed drop is 17.5% (pc.80 MRT rho.25) and fixed baselines range 17.5%-52.7%.',
   'Heuristic wcr 0.3867 vs best fixed wcr 0.2967 (+0.090, +30% relative) and reward +5.37 vs -1.94; hence high load with clear optimization room for DRL.',
   'lambda=6: heuristic drop 0.00%, fixed best drop 4.95%; too little headroom at the strong heuristic. lambda=10: heuristic drop 19.3% and all baselines >=32.6% drop (too close to collapse).'],
 'best_heuristic':{
   'name':'urgency_aware_grid',
   'type':'HEURISTIC-MPC: per-slot structured candidate grid (4 p_c x 3 mix x 2 alpha modes x 4 beta modes x 2 uniform rho levels = 192 exact evaluates) scored by exact one-step task reward + next-slot unavoidable deadline-drop penalty, then per-user rho coordinate ascent over levels 0-3 for active users (up to 8*4=32 more evaluates). Mean 224 evaluates/slot, 4480/episode, 1.84 s/episode; generic, no SCA, no DRL, no queue info beyond current ctx.',
   'config':fin['policies']['urgency_aware_grid']['config'],
   'summary':{k:fin['policies']['urgency_aware_grid']['summary'][k] for k in ('n_episodes','total_completed_tasks','total_dropped_tasks','pooled_drop_ratio','pooled_completion_rate','pooled_accuracy_weighted_completion_rate','mean_accuracy_completed_weighted','mean_worst_user_drop_ratio','max_worst_user_drop_ratio','mean_reward_per_episode','std_reward_per_episode','frac_episodes_drop_le_1pct')}},
 'best_rule_heuristic':{
   'name':f['heuristic_search']['best_config_name'],
   'config':f['heuristic_search']['best_config'],
   'selection':'small grid 192 configs on train seeds 20000/2100000/3000000 episodes [0,1] at lambda=8; objective pooled wcr',
   'train_wcr':f['heuristic_search']['best_summary']['pooled_accuracy_weighted_completion_rate'],
   'final_summary':{k:fin['policies']['urgency_rule_tuned']['summary'][k] for k in ('n_episodes','total_completed_tasks','total_dropped_tasks','pooled_drop_ratio','pooled_completion_rate','pooled_accuracy_weighted_completion_rate','mean_worst_user_drop_ratio','mean_reward_per_episode')}},
 'comparison':fin['comparison'],
 'myopic_sca':{
   'algorithm':'per slot: single-start SCA lineage from MRT(rho_c=.20), rho0=.25, Alg1<->SCA-B (E_ROUNDS=4, max_iter=600); ignores queues; solution W projected to env structured action: p_c=||w0||^2/Ptx, beta~||wk||^2, alpha via real least squares on MRT, mix via projection onto [mrt,rzf] line; env then rebuilds W and evaluates exactly.',
   'episodes':4,
   'episode_indices':[0,1,2,3],
   'summary':{k:fin['policies']['myopic_rate_sca']['summary'][k] for k in ('n_episodes','total_arrived_tasks','total_completed_tasks','total_dropped_tasks','pooled_drop_ratio','pooled_completion_rate','pooled_accuracy_weighted_completion_rate','mean_accuracy_completed_weighted','mean_worst_user_drop_ratio','mean_reward_per_episode')},
   'per_episode':sca_eps,
   'projection_loss_note':'SCA returns unstructured (K+1,M) beams; TaskDynamicEnv only executes MRT/RZF-interpolated structured actions, so W is projected. Mean SCA sum_c 1550-1645 Mbps collapses to ~315-320 Mbps after projection (private beam directions outside span); projected SCA is thus a weak executable myopic baseline, not the SCA upper bound. Direct evaluate(SCA W) equals solver value. Solver emitted occasional cvxpy inaccurate-solution warnings; rho returned always .25 (rho_fixed) on all slots.'},
 'files':{'script':'scripts/task_baselines.py','config':'configs/drl_task_baselines.yaml','calibration':'results/task_env_calibration.json','final':'results/task_baseline_recommended.json','manifest':'results/task_baseline_manifest.json'},
 'rerun_commands':['cd E:\\Graduation_project\\project-main\\drl','..\\envs\\rsma_sem\\python.exe scripts\\task_baselines.py --stage all   # full scan+search+12-ep final','..\\envs\\rsma_sem\\python.exe scripts\\task_baselines.py --stage final # final only at config recommended_lambda=8.0']
}
json.dump(out,open('results/task_baseline_summary.json','w',encoding='utf-8'),ensure_ascii=False,indent=2)
print('wrote summary; new table exists:',out['accuracy']['new_table_exists_at_summary_time'])
print('comparison rows',len(out['comparison']))
