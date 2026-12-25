"""Thesis figures independent of the load sweep."""
from plot_road_final import plt, np, json, Path, colors, save, out


def semantic(directory=out, calibrated=False):
    filename = 'road_bleu1.json' if calibrated else 'greedy_bleu1.json'
    table = json.loads((Path('../semantic/results/v2x_domain')/filename).read_text())
    fig, ax = plt.subplots(figsize=(3.5,2.7))
    fig.subplots_adjust(left=.16,right=.96,bottom=.19,top=.96)
    snr = table['snr_grid_db'] if calibrated else np.arange(0,21,5)
    levels = [1.,.5625,.4375,.25] if calibrated else [1.,.55,.4,.25]
    for rho,marker,color,ls in zip(levels,['o','s','^','D'],
                                  [*colors,'#735193'],['-','--','-.',':']):
        y = (table['values_bleu1'][table['rho_levels_asc'].index(rho)] if calibrated else
             [table[f'rho={rho:.3f}_snr={db}dB'] for db in snr])
        ax.plot(snr,y,marker=marker,color=color,ls=ls,mfc='white',ms=4,lw=1.2,
                label=rf'$\rho={rho:g}$')
    ax.grid(lw=.4,color='.84')
    ax.set(xticks=snr,xlabel='信噪比 (dB)',ylabel='BLEU-1',ylim=(0 if calibrated else .28,.76))
    ax.legend(loc='lower right',ncol=2,columnspacing=.9,framealpha=1,fancybox=False)
    save(fig,'semantic',directory)


def latency(data=None,directory=out):
    if data is None:
        data = json.loads((out/'road300_summary.json').read_text())
    fig, ax = plt.subplots(figsize=(3.5,2.85))
    fig.subplots_adjust(left=.17,right=.97,bottom=.15,top=.79)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='.84',lw=.45)
    for i,(key,label) in enumerate([('PPO','PPO'),('Heuristic','八档搜索启发式'),('MaxWeight','MaxWeight')]):
        x = np.arange(2)+(i-1)*.245
        med,hi = np.array([data[l][key]['decision_ms'] for l in ('12','14')]).T
        ax.bar(x,med-.1,.215,bottom=.1,label=label,color=colors[i],edgecolor='black',linewidth=.45)
        ax.vlines(x,med,hi,color='black',lw=.7)
        ax.hlines(hi,x-.04,x+.04,color='black',lw=.7)
    ax.set_yscale('log')
    ax.set_ylim(.1,max(10,max(data[l][m]['decision_ms'][1] for l in ('12','14')
                              for m in ('PPO','Heuristic','MaxWeight'))*1.6))
    ax.set_ylabel('决策耗时 (ms)')
    ax.set_xticks([0,1],[r'$\lambda=12$',r'$\lambda=14$'])
    ax.axhline(5,color='.25',ls='--',lw=.7)
    ax.text(.5,6,'5 ms',ha='center')
    fig.legend(loc='upper center',frameon=False,ncol=3,handlelength=1,columnspacing=.75,handletextpad=.3)
    save(fig,'latency',directory)


if __name__=='__main__':
    semantic()
    latency()
