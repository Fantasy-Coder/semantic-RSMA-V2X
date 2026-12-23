import json, yaml, os, hashlib
p='results/ordinary_dynamic_eval.json'
d=json.load(open(p,encoding='utf-8'))
main='ordinary_dynamic_v1_heur_pc080'
with open(f'runs/{main}/config_used.yaml',encoding='utf-8') as f:
    main_cfg=yaml.safe_load(f)
d['main_run']={
 'tag':main,'seed':0,'run_dir':f'runs/{main}','ckpt':f'runs/{main}/ckpt_best.pt',
 'ckpt_sha256':d['policies'][main]['ckpt_sha256'],'ckpt_iter':d['policies'][main]['ckpt_iter'],
 'selection':'ckpt_best.pt by validation score (constrained: val_reward - 200*max(0,val_drop-0.015)) on val seeds 9000000+/9100000+/9200000+; 24 val episodes',
 'config_used':main_cfg,
 'train_summary':d['policies'][main]['train_summary'],
 'note':'Final inference is pure deterministic DRL forward pass (no SCA, no heuristic). Only the initial lower-head bias before PPO training was set to a structured prior (p_c=0.80, mix=0, beta/alpha uniform), then trained for 220 PPO iterations.'
}
d['policies'][main]['init_mode']='heuristic_mrt_pc080'
d['diagnostic']={
 'warmstart_check':{
   'static_ckpt':'runs/ordinary_static/ckpt_best.pt','static_state_dim':29,'dynamic_state_dim':77,'dynamic_user_dim':9,'dynamic_lower_in_dim':85,'lower_action_dim':25,
   'result':'hdrl.dynamic_ppo_v2._warmstart loads without shape/layout error (state 29->77 per-user block mapping verified for first layer; log_std copied; critic first layer mapped).',
   'policy_issue':'Static lower head is saturated: deterministic pre-tanh lower outputs up to ~13, beta one-hot on user 3 and alpha ~one-hot; rho clipped to 0.2. Frozen static-init on 24 eval episodes: served 186.3 Mbps, drop 0.6723, reward -136.71.'
 },
 'plain_official_run':{
   'tag':'ordinary_dynamic_v1','cmd':'scripts/train_dynamic_v2.py --cfg configs/drl_urllc_ordinary_m130.yaml --iters 450 --set ppo.val_episodes=24 --set ppo.val_every=5 --set ppo.save_every=25',
   'status':'manually stopped at iter 181 (job cancelled after 126 s; not exhausted) because policy stayed frozen at served ~180-190 Mbps / drop ~0.67 from iter 1 to 185',
   'eval_24ep_ckpt_best':{k:d['policies']['ordinary_dynamic_v1'][k] for k in ('ckpt_iter','reward_mean','served_mbps_mean','drop_ratio_mean','drop_ratio_max','feasible_rate','episodes_le_1pct')}
 },
 'adapted_runs':{
   'trainer':'scripts/train_ordinary_dynamic.py (subclass of unmodified hdrl.dynamic_ppo_v2.DynamicPPOTrainerV2; post-warmstart lower.mu zeroed and log_std reset to -0.7)',
   'ordinary_dynamic_v1_adapt':'reset lower head; lr 1e-3/1e-3 -> 1e-4/1e-4 cosine over 350, epochs 8, ent 0.001, target_kl 0.1; 350 iters; val served 179 at best iter 350; eval served 175.9, drop 0.6785',
   'ordinary_dynamic_v1_adapt_lr3e4':'same reset; lr 3e-4/1e-3 -> 3e-5/1e-4 cosine over 400, epochs 6, ent 0.0002, target_kl 0.05; 350 iters; eval served 175.1, drop 0.6793',
   'ordinary_dynamic_v1_heur_pc080':'MAIN: heuristic structured lower-head bias (p_c=0.80, mix~0, beta/alpha uniform) on top of static warmstart hidden layers; 220 iters; val best_iter 220; eval served 266.2, drop 0.5923, reward -118.37, feasible 1.0, <=1% 0/24',
   'ordinary_dynamic_v1_heur_pc090':'heuristic p_c=0.90 bias; 220 iters; ckpt_best is iter 10 (val reward -121.11); eval served 256.4, drop 0.6010'
 },
 'structured_action_probe':{
   'what':'360 fixed deterministic structured heuristics (p_c in {.2,.25,.3,.4,.6,.8}, mix in {0,.25,.5,.75,1}, beta in {uniform,queue,urgency,urgency^2}, alpha in {uniform,g0_softmax,urgency}, rho=0.25) evaluated on the 4 shared eval episodes 0-3 with hdrl.dynamic_env only',
   'best_reward_policy':{'p_c':0.80,'mix':0.0,'beta':'queue/urgency_weighted','alpha':'uniform/urgency','reward_mean':-124.47,'served_mbps_mean':238.8,'drop_ratio_mean':0.6155},
   'interpretation':'The official lower action family ({p_c, beta, alpha, mix} -> MRT/RZF mixture) appears to cap far below SCA on this high-load deadline task; even strong hand-set priors inside the family reach only ~239-322 Mbps (urgency_aware_grid 321.6). This explains why DRL in the same family stays around 176-266 Mbps and cannot approach myopic_sca_3start 900.6 Mbps / 6.86% drop.'
 },
 'caveats':[
   'No DRL variant approaches the SCA baseline: best DRL is -629 Mbps served and +51.5 pp drop vs myopic_sca_3start on the same episodes 0-3.',
   'MAIN run initialization uses p_c=0.80, mix=0 derived from a heuristic probe on eval episodes 0-3 (and the existing urgency_aware_grid used the same p_c grid), so its 24-episode absolute numbers are not from a completely untouched-seed design; the clean zero-head runs ordinary_dynamic_v1_adapt / _lr3e4 reach only ~175-176 Mbps with drop ~0.68 and confirm the negative conclusion.',
   'Baseline numbers (myopic_sca_3start, urgency_aware_grid) are read from existing shared results/ordinary_load_recommended_n4.json (4 eval episodes, same seeds/env/dynamics), not re-run here.',
   'Plain official-config run ordinary_dynamic_v1 was killed early (iter 181/450); it has no completed train_summary.json and its ckpt_best.pt is from training iteration 1.'
 ]
}
json.dump(d,open(p,'w',encoding='utf-8'),ensure_ascii=False,indent=1)
print('updated',p,'size',os.path.getsize(p))
