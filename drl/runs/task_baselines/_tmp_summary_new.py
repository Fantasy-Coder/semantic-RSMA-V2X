import json,time,os,sys
sys.path.insert(0,'.')
from hdrl.semantic_accuracy import DEFAULT_NEW_TABLE_PATH
f=json.load(open('results/task_baseline_recommended.json',encoding='utf-8'))
c=json.load(open('results/task_env_calibration.json',encoding='utf-8'))
old=json.load(open('results/task_baseline_summary_old.json',encoding='utf-8'))
fin=f['final']; lam=fin['recommended_lambda']; rows=fin['comparison']
by={r['policy']:r for r in rows}
h=by['urgency_aware_grid']; ff=by['fixed_pc080_mrt_rho025']; rule=by['urgency_rule_tuned']; sca=by['myopic_rate_sca']
scan=c['load_scan']
def scanrow(name,lamv,key):
    return scan['policies'][name]['per_lambda'][f'{lamv:g}']['summary'].get(key)
rec=c['recommendation']
p=fin['policies']['myopic_rate_sca']; sca_eps=[]
for e in p['episodes']:
    st=e.get('policy_stats',{})
    sca_eps.append({'episode_idx':e['episode_idx'],'drop_ratio':e['drop_ratio'],'accuracy_weighted_completion_rate':e['accuracy_weighted_completion_rate'],'completed_tasks':e['completed_tasks'],'dropped_tasks':e['dropped_tasks'],'worst_user_drop_ratio':e['worst_user_drop_ratio'],'reward':e['reward'],'mean_accuracy_completed':e['mean_accuracy_completed'],'sum_c_sca_mean_mbps':st.get('sum_c_sca',{}).get('mean'),'sum_c_W_eval_mean_mbps':st.get('sum_c_W_eval',{}).get('mean'),'sum_c_projected_mean_mbps':st.get('sum_c_proj',{}).get('mean'),'lineage_wall_s_mean':st.get('lineage_wall_s',{}).get('mean'),'slots':st.get('slots')})
# shared first 4 episodes
first4=[]
for name,pp in fin['policies'].items():
    eps=[e for e in pp['episodes'] if e['episode_idx'] in (0,1,2,3)]
    arr=sum(e['arrived_tasks'] for e in eps); comp=sum(e['completed_tasks'] for e in eps); drop=sum(e['dropped_tasks'] for e in eps); wgt=sum(e['weighted_completed'] for e in eps)
    first4.append({'policy':name,'n_episodes':len(eps),'arrived_tasks':arr,'completed_tasks':comp,'dropped_tasks':drop,'pooled_drop_ratio':drop/arr,'pooled_completion_rate':comp/arr,'accuracy_weighted_completion_rate':wgt/arr,'mean_worst_user_drop_ratio':sum(e['worst_user_drop_ratio'] for e in eps)/len(eps),'mean_reward_per_episode':sum(e['reward'] for e in eps)/len(eps)})
out={
 'timestamp':time.strftime('%Y-%m-%d %H:%M:%S'),
 'accuracy':{
   'source_used_for_all_runs':fin['accuracy']['source'],'fallback':fin['accuracy']['fallback'],'path':fin['accuracy']['path'],'mtime':fin['accuracy']['mtime'],'size_bytes':fin['accuracy']['size_bytes'],
   'new_table_exists_at_summary_time':os.path.isfile(DEFAULT_NEW_TABLE_PATH),
   'note':'FINAL calibration/search/recommended results use the retrained v2x_domain table (new_v2x_domain, fallback=false). Old-archive results are preserved in *_old.json files.'},
 'recommended_lambda_tasks_per_slot_per_user':lam,
 'recommended_arrival_Mbps_per_user':lam*0.025/0.005,
 'recommendation_rule':rec.get('rule'),
 'recommendation_per_lambda':rec.get('per_lambda'),
 'why':[
   f"lambda=8: urgency_aware_grid heuristic pooled drop {h['pooled_drop_ratio']*100:.2f}% over 12 final episodes ({scanrow('urgency_aware_grid',8.0,'pooled_drop_ratio')*100:.2f}% on 4-ep scan), inside the 2-10% target band; strongest fixed drop is {ff['pooled_drop_ratio']*100:.2f}% (pc.80 MRT rho.25); fixed baselines span 17.50%-52.67% drop.",
   f"At lambda=8 heuristic wcr {h['accuracy_weighted_completion_rate']:.4f} vs best fixed {ff['accuracy_weighted_completion_rate']:.4f} (+{h['accuracy_weighted_completion_rate']-ff['accuracy_weighted_completion_rate']:.4f}), reward {h['mean_reward_per_episode']:+.3f} vs {ff['mean_reward_per_episode']:+.3f}; clear optimization room.",
   "lambda=6: heuristic drop 0.00% (too little headroom); lambda=10: heuristic drop 19.4% and all baselines >=32.6% drop (near collapse)."],
 'best_heuristic':{
   'name':'urgency_aware_grid',
   'type':'HEURISTIC-MPC: per-slot structured candidate grid (4 p_c x 3 mix x 2 alpha modes x 4 beta modes x 2 uniform rho levels = 192 exact evaluates) scored by exact one-step task reward + next-slot unavoidable deadline-drop penalty, then per-user rho coordinate ascent over levels 0-3 for active users (up to 32 more evaluates). Mean 224 evaluates/slot, 4480/episode; 0.94 s/episode in the new-table final run. Generic, no SCA, no DRL; only current ctx.',
   'config':fin['policies']['urgency_aware_grid']['config'],
   'summary':{k:fin['policies']['urgency_aware_grid']['summary'][k] for k in ('n_episodes','total_completed_tasks','total_dropped_tasks','pooled_drop_ratio','pooled_completion_rate','pooled_accuracy_weighted_completion_rate','mean_accuracy_completed_weighted','mean_worst_user_drop_ratio','max_worst_user_drop_ratio','mean_reward_per_episode','std_reward_per_episode','frac_episodes_drop_le_1pct')}},
 'best_rule_heuristic':{
   'name':f['heuristic_search']['best_config_name'],
   'config':f['heuristic_search']['best_config'],
   'selection':'small grid 192 configs on train seeds 20000/2100000/3000000 episodes [0,1] at lambda=8; objective pooled wcr',
   'train_wcr':f['heuristic_search']['best_summary']['pooled_accuracy_weighted_completion_rate'],
   'final_summary':{k:fin['policies']['urgency_rule_tuned']['summary'][k] for k in ('n_episodes','total_completed_tasks','total_dropped_tasks','pooled_drop_ratio','pooled_completion_rate','pooled_accuracy_weighted_completion_rate','mean_worst_user_drop_ratio','mean_reward_per_episode')}},
 'comparison':rows,
 'comparison_shared_first4_episodes':first4,
 'myopic_sca':{
   'algorithm':'per slot: single-start SCA lineage from MRT(rho_c=.20), rho0=.25, Alg1<->SCA-B (E_ROUNDS=4, max_iter=600); ignores queues; solution W projected to env structured action: p_c=||w0||^2/Ptx, beta~||wk||^2, alpha via real least squares on MRT, mix via projection onto [mrt,rzf] line; env then rebuilds W and evaluates exactly.',
   'episodes':4,'episode_indices':[0,1,2,3],
   'summary':{k:fin['policies']['myopic_rate_sca']['summary'][k] for k in ('n_episodes','total_arrived_tasks','total_completed_tasks','total_dropped_tasks','pooled_drop_ratio','pooled_completion_rate','pooled_accuracy_weighted_completion_rate','mean_accuracy_completed_weighted','mean_worst_user_drop_ratio','mean_reward_per_episode')},
   'per_episode':sca_eps,
   'projection_loss_note':'SCA returns unstructured (K+1,M) beams; TaskDynamicEnv only executes MRT/RZF-interpolated structured actions, so W is projected. Mean SCA sum_c 1550-1645 Mbps collapses to ~313-320 Mbps after projection (private beam directions outside span); projected SCA is a weak executable myopic baseline, not the SCA upper bound. Direct evaluate(SCA W) equals solver value. Solver emitted occasional cvxpy inaccurate-solution warnings; rho returned always .25 (rho_fixed) on all slots. Drop counts are accuracy-independent and identical to old-table run; wcr/reward changed with the new A(rho,gamma).'},
 'old_table_reference':{
   'preserved_files':['results/task_env_calibration_old.json','results/task_baseline_recommended_old.json','results/task_baseline_manifest_old.json','results/task_baseline_summary_old.json'],
   'accuracy_source':'old_archive_fallback','fallback':True,'recommended_lambda':old.get('recommended_lambda_tasks_per_slot_per_user'),
   'best_heuristic_old':old.get('best_heuristic',{}).get('summary'),
   'note':'All *_old.json files were copied before the new-table rerun and are not overwritten by the new results.'},
 'files':{'script':'scripts/task_baselines.py','config':'configs/drl_task_baselines.yaml','calibration':'results/task_env_calibration.json','final':'results/task_baseline_recommended.json','manifest':'results/task_baseline_manifest.json'},
 'rerun_commands':['cd E:\\Graduation_project\\project-main\\drl','..\\envs\\rsma_sem\\python.exe scripts\\task_baselines.py --stage all   # full scan+search+12-ep final','..\\envs\\rsma_sem\\python.exe scripts\\task_baselines.py --stage final # final only at config recommended_lambda=8.0']
}
json.dump(out,open('results/task_baseline_summary.json','w',encoding='utf-8'),ensure_ascii=False,indent=2)
print('wrote new-table summary; source=',out['accuracy']['source_used_for_all_runs'],'new table exists=',out['accuracy']['new_table_exists_at_summary_time'])
print('heuristic',h['pooled_drop_ratio'],h['accuracy_weighted_completion_rate'],h['mean_reward_per_episode'])
print('first4'); 
for r in first4: print(f"{r['policy']:28s} drop={r['pooled_drop_ratio']:.4f} wcr={r['accuracy_weighted_completion_rate']:.4f} rew={r['mean_reward_per_episode']:.3f}")
