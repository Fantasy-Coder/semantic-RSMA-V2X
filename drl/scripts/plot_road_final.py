"""Publication figures at single- and double-column print widths."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

out = Path('results')
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','Arial'],
    'mathtext.fontset':'stix','font.size':8,'legend.fontsize':7.5,'axes.linewidth':.65,
    'xtick.direction':'in','ytick.direction':'in','pdf.fonttype':42,'axes.unicode_minus':False})
colors = ['#3267A5','#D56347','#5C9979']
markers = ['o','s','^']


def save(fig,name,directory=out):
    for ext in ('pdf','png'):
        fig.savefig(directory/f'road300_{name}.{ext}',dpi=600)
    plt.close(fig)


def training(prefix='roadFull300PPO',directory=out):
    fig,ax = plt.subplots(figsize=(3.5,2.48))
    fig.subplots_adjust(left=.15,right=.96,bottom=.20,top=.96)
    runs = []
    for seed in range(3):
        path = Path(f'runs/{prefix}16_s{seed}/train_log.csv')
        rows = list(csv.DictReader(path.read_text().splitlines()))
        assert [int(r['iter']) for r in rows] == list(range(1,301))
        runs.append([float(r['mean_reward']) for r in rows])
    for i,load in enumerate((12,14)):
        steps = np.arange(i+1,301,2)
        y = np.mean(runs,axis=0)[steps-1]
        smooth = [y[max(0,j-9):j+1].mean() for j in range(len(y))]
        ax.plot(steps,y,color=colors[i],lw=.45,alpha=.26)
        ax.plot(steps,smooth,['-','--'][i],color=colors[i],lw=1.15,marker=markers[i],
                mfc='white',ms=3.4,markevery=14,label=rf'$\lambda={load}$')
    ax.set(xlim=(0,300),xlabel='PPO 更新轮次',ylabel='平均训练奖励')
    ax.grid(lw=.4,color='.83')
    ax.legend(loc='lower right',framealpha=1,fancybox=False,edgecolor='.4')
    save(fig,'training',directory)


def compare(data,methods,labels,name):
    n = 3 if name=='main' else 2
    fig,axes = plt.subplots(1,n,figsize=(7.16,2.55))
    fig.subplots_adjust(left=.074,right=.975,bottom=.24,top=.82,wspace=.36)
    for j,ax in enumerate(axes):
        ax.grid(axis='y',color='.83',lw=.45)
        ax.set_axisbelow(True)
        for i,m in enumerate(methods):
            rows = [data[l][m] for l in ('12','14')]
            x = np.arange(2)+(i-1)*.245
            if j==2:
                y,upper = np.array([r['decision_ms'] for r in rows]).T
            else:
                y = [r[['drop','wcr'][j]] for r in rows]
            base = .1 if j==2 else 0
            ax.bar(x,np.asarray(y)-base,bottom=base,width=.218,color=colors[i],
                   edgecolor='#232c39',linewidth=.45,label=labels[i])
            if j==2:
                ax.vlines(x,y,upper,color='black',lw=.75)
                ax.hlines(upper,x-.05,x+.05,color='black',lw=.75)
        ax.set_xticks([0,1],[r'$\lambda=12$',r'$\lambda=14$'])
        ax.set_xlim(-.43,1.43)
        ax.set_xlabel(['(a) 丢包率 (%)','(b) 语义加权完成率 (%)','(c) 决策耗时 (ms)'][j])
        if j==2:
            ax.set_yscale('log')
            ax.set_ylim(.1,2000)
            ax.axhline(5,color='.3',ls='--',lw=.7)
            ax.text(.5,7,'5 ms',ha='center',fontsize=7)
        elif j==1:
            ax.set_ylim(0,60)
        else:
            ax.set_ylim(0,18 if n==3 else 14)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,handletextpad=.2)
    save(fig,name)


def paired_effects(data):
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.8))
    fig.subplots_adjust(left=.09, right=.98, bottom=.21, top=.84, wspace=.26)
    for ax, key, title in zip(axes, ['SDMA', 'Fixed'],
                              ['(a) RSMA 相对 SDMA', '(b) 动态压缩相对固定压缩比 0.25']):
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='.84', lw=.45)
        ax.axhline(0, color='black', lw=.7)
        for i, load in enumerate(('12','14')):
            r = data[load][key]
            y = np.array(r['drop_reduction_wcr_gain'])
            low, high = np.array(r['intervals']).T
            ax.bar(np.arange(2)+(i-.5)*.36, y, width=.32, color=colors[i],
                   edgecolor='#232c39', linewidth=.45, label=rf'$\lambda={load}$',
                   yerr=[y-low,high-y], error_kw=dict(lw=.8,capsize=3,capthick=.8))
        ax.set_xticks([0,1],['丢包率降低','语义加权完成率提高'])
        ax.set_xlabel(title)
        ax.set_ylabel('变化量（百分点）')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center',ncol=2,frameon=False)
    save(fig,'effects')


def actions(data):
    rows = json.loads((out/'road300_paired.json').read_text())
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.65), sharey=True)
    fig.subplots_adjust(left=.09,right=.985,bottom=.23,top=.84,wspace=.12)
    power = np.array([0,.05,.1,.2,.35,.5,.7,.9])
    for i, load in enumerate((12,14)):
        rho = np.array(data[str(load)]['PPO']['rho_counts'])
        p = np.array([v for l,_,r in rows if l==load for s in range(3)
                      for v in r[f'PPO{s}']['powers']])
        counts = np.isclose(p[:,None],power).sum(0)
        assert counts.sum()==1440 and rho.sum()==5760
        for ax, values in zip(axes,[rho,counts]):
            ax.bar(np.arange(len(values))+(i-.5)*.4,100*values/values.sum(),
                   width=.37,color=colors[i],edgecolor='#232c39',linewidth=.45,
                   label=rf'$\lambda={load}$')
    axes[0].set_ylabel('选择频率（%）')
    for ax, levels, title in zip(axes,[[.25,.3,.4,.55,.7,.85,1],power],
                                 ['(a) 调度用户压缩比','(b) 策略请求的公共功率比例']):
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='.84', lw=.45)
        ax.set_xticks(range(len(levels)),[f'{v:g}' for v in levels],fontsize=7)
        ax.set_ylim(0,100)
        ax.set_xlabel(title)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
    save(fig,'actions')


if __name__=='__main__':
    training()
    data = json.loads((out/'road300_summary.json').read_text())
    paired_effects(data)
    actions(data)
    compare(data,['PPO','Heuristic','MaxWeight'],['RSMA-PPO','八档功率搜索启发式','MaxWeight'],'main')
    compare(data,['PPO','SDMA','Fixed'],['RSMA-PPO 动态压缩','SDMA-PPO 动态压缩','RSMA-PPO 固定压缩比 0.25'],'controls')
