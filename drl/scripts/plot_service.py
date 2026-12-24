"""Render thesis figures from validation logs and paired test episodes."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],
                     'axes.unicode_minus':False, 'font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#8b97a5','axes.labelcolor':'#26374b',
                     'text.color':'#203249','svg.fonttype':'path'})
colors = ['#64748b','#00796b']


def save(fig, name):
    for ext in ['png','svg']:
        fig.savefig(f'results/{name}.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)


def curves():
    fig, axes = plt.subplots(1,2,figsize=(9,3.6),layout='constrained')
    for ax,load in zip(axes,[16,18]):
        for name,label,c in zip(['conditional','service'],['原条件 PPO','改进条件 PPO'],colors):
            seeds = []
            for seed in range(3):
                folder = Path(f'runs/{name}{load}_s{seed}')
                initial = json.loads((folder/'train_summary.json').read_text())['val_initial']['val_reward']
                with (folder/'train_log.csv').open(encoding='utf-8-sig') as f:
                    rows = [r for r in csv.DictReader(f) if r['val_reward'] and int(r['iter'])%20==0]
                x = [0]+[int(r['iter']) for r in rows]
                seeds.append([initial]+[float(r['val_reward']) for r in rows])
            y = np.mean(seeds,axis=0)
            ax.fill_between(x,np.min(seeds,axis=0),np.max(seeds,axis=0),color=c,alpha=.12)
            ax.plot(x,y,'o-',ms=4,lw=2,color=c,label=label)
        ax.set(title=f'λ = {load}',xlabel='PPO 更新次数',xticks=x)
        ax.grid(axis='y',alpha=.22)
        ax.legend(frameon=False,fontsize=9)
    axes[0].set_ylabel('验证集平均回合奖励')
    save(fig,'service_learning')


def differences():
    data = json.loads(Path('results/service_zf.json').read_text())
    fig,ax = plt.subplots(figsize=(8,3.6),layout='constrained')
    ax.axvline(0,color='#8994a3',ls='--',lw=1)
    for load,offset,c,marker in zip(['16','18'],[.14,-.14],colors,['s','o']):
        paired = data[load]['288']['paired_reward']
        a = np.array([paired[k] for k in ['prior','conditional','rule']])
        ax.errorbar(a[:,0],np.array([2,1,0])+offset,xerr=a[:,0]-a[:,1],fmt=marker,
                    color=c,lw=2,capsize=4,label=f'λ = {load}')
    ax.set_yticks([2,1,0],['相对未训练先验','相对原条件 PPO','相对四候选规则'])
    ax.set_ylim(-.55,2.5)
    ax.set_xlabel('改进条件 PPO 的平均回合奖励差（配对 95% 置信区间）')
    ax.legend(frameon=False,ncol=2,loc='lower right')
    ax.grid(axis='x',alpha=.18)
    save(fig,'service_gain')


if __name__ == '__main__':
    curves()
    differences()
