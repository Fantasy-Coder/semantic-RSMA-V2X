import json,numpy as np
for n in (24,48):
 d=json.load(open(f'results/task_baseline_recommended_{n}ep.json',encoding='utf-8'))['final']
 print('===',n,'ep===')
 for name in ('urgency_aware_grid','rho_greedy_pc080_mrt','fixed_pc080_mrt_rho025','fixed_pc020_mix050_rho025','myopic_rate_grid'):
  eps=d['policies'][name]['episodes']; s=d['policies'][name]['summary']
  vals={k:np.array([e[k] for e in eps],dtype=float) for k in ('reward','accuracy_weighted_completion_rate','drop_ratio','worst_user_drop_ratio','completed_tasks')}
  print(f"{name:28s} reward={vals['reward'].mean():.4f}±{vals['reward'].std(ddof=1):.4f} wcr={vals['accuracy_weighted_completion_rate'].mean():.4f}±{vals['accuracy_weighted_completion_rate'].std(ddof=1):.4f} drop={vals['drop_ratio'].mean():.4f}±{vals['drop_ratio'].std(ddof=1):.4f} worst={vals['worst_user_drop_ratio'].mean():.4f}±{vals['worst_user_drop_ratio'].std(ddof=1):.4f} completed={vals['completed_tasks'].mean():.1f}±{vals['completed_tasks'].std(ddof=1):.1f} pooled_wcr={s['pooled_accuracy_weighted_completion_rate']:.4f} pooled_drop={s['pooled_drop_ratio']:.4f}")
