"""Aggregate counts within paired episodes and draw thesis load figures."""
from plot_road_final import plt, np, json, colors, out, save

loads = (8,10,12,14,16,18)
names = {'PPO':'RSMA-PPO','Heuristic':'八档功率搜索启发式','MaxWeight':'MaxWeight',
         'SDMA':'SDMA-PPO','Fixed':'ρ = 0.25','Medium':'ρ = 0.55','Plain':'ρ = 1.00'}


def summarize(data, episodes=range(2400,2412), check_previous=True):
    assert [(l,i) for l,i,_ in data] == [(l,i) for l in loads for i in episodes]
    result = {}
    for load in loads:
        rows = [r for l,i,r in data if l==load]
        d = result[load] = {}
        for m in names:
            keys = [m] if m in ('Heuristic','MaxWeight') else [m+str(s) for s in range(3)]
            values = np.array([[[r[k][field] for field in ('arrived','completed','weighted')]
                                for k in keys] for r in rows]).mean(1)
            n,c,w = values.sum(0)
            metrics = d[m] = dict(drop=100*(1-c/n),wcr=100*w/n)
            if m == 'PPO':
                ref = values
                continue
            assert np.array_equal(ref[:,0],values[:,0])
            ix = np.random.default_rng(1234).integers(len(rows),size=(10000,len(rows)))
            diff = 100*(ref-values)[:,1:]
            boot = diff[ix].sum(1)/ref[ix,0].sum(1)[:,None]
            metrics['gain'] = (diff.sum(0)/n).tolist()
            metrics['ci'] = np.percentile(boot,[2.5,97.5],axis=0).T.tolist()
    if not check_previous:
        return result
    old = json.loads((out/'road300_summary.json').read_text())
    for load in (12,14):
        for m in old[str(load)]:
            for k in ('drop','wcr'):
                assert np.isclose(result[load][m][k],old[str(load)][m][k])
    return result


def figure(stats, methods, suffix, directory=out, medium_label='ρ = 0.55'):
    fig,axes = plt.subplots(1,2,figsize=(7.16,2.86))
    fig.subplots_adjust(left=.08,right=.976,bottom=.20,top=.81,wspace=.29)
    for ax,key,title in zip(axes,['drop','wcr'],['丢包率 (%)','语义加权完成率 (%)']):
        for i,m in enumerate(methods):
            label = '动态压缩' if suffix=='rho' and m=='PPO' else names[m]
            if m=='Medium':
                label = medium_label
            ax.plot(loads,[stats[l][m][key] for l in loads],color=[*colors,'#745597'][i],
                    marker='os^D'[i],ls=['-','--','-.',':'][i],ms=4,mfc='white',lw=1.15,label=label)
        ax.set(xticks=loads,xlabel='每车每时隙平均到达任务数 λ',ylabel=title)
        ax.grid(lw=.4,color='.83')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=len(methods),
               frameon=False,columnspacing=1.4)
    save(fig,'loads_'+suffix,directory)


if __name__ == '__main__':
    stats = summarize(json.loads((out/'road300_loads.json').read_text()))
    (out/'road300_loads_summary.json').write_text(json.dumps(stats,indent=2))
    figure(stats,['PPO','Heuristic','MaxWeight'],'main')
    figure(stats,['PPO','SDMA'],'rsma')
    figure(stats,['PPO','Fixed','Medium','Plain'],'rho')
    for l,d in stats.items():
        print(l, ' '.join(f"{m} {r['drop']:.2f}/{r['wcr']:.2f}" for m,r in d.items()))
