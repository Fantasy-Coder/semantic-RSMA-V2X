import json
f=json.load(open('results/task_baseline_recommended.json',encoding='utf-8'))
s=json.load(open('results/task_baseline_summary.json',encoding='utf-8'))
rows=[]
for name,p in f['final']['policies'].items():
    eps=[e for e in p['episodes'] if e['episode_idx'] in (0,1,2,3)]
    arr=sum(e['arrived_tasks'] for e in eps); comp=sum(e['completed_tasks'] for e in eps); drop=sum(e['dropped_tasks'] for e in eps); wgt=sum(e['weighted_completed'] for e in eps)
    rows.append({'policy':name,'n_episodes':len(eps),'arrived_tasks':arr,'completed_tasks':comp,'dropped_tasks':drop,'pooled_drop_ratio':drop/arr,'pooled_completion_rate':comp/arr,'accuracy_weighted_completion_rate':wgt/arr,'mean_worst_user_drop_ratio':sum(e['worst_user_drop_ratio'] for e in eps)/len(eps),'mean_reward_per_episode':sum(e['reward'] for e in eps)/len(eps)})
s['comparison_shared_first4_episodes']=rows
json.dump(s,open('results/task_baseline_summary.json','w',encoding='utf-8'),ensure_ascii=False,indent=2)
for r in rows: print(f"{r['policy']:28s} drop={r['pooled_drop_ratio']:.4f} wcr={r['accuracy_weighted_completion_rate']:.4f} rew={r['mean_reward_per_episode']:.3f} worstDrop={r['mean_worst_user_drop_ratio']:.4f}")
