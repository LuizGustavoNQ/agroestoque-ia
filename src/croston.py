from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'data' / 'previsoes'

def croston(values, alpha):
    z = p = None
    last = -1
    for i, x in enumerate(values):
        if x > 0:
            if z is None:
                z, p = float(x), float(i + 1)
            else:
                z += alpha * (x-z)
                p += alpha * (i-last-p)
            last = i
    return z/p if z is not None else 0.0

def main():
    w = pd.read_csv(ROOT/'data/processed/historico_semanal.csv', parse_dates=['semana']).sort_values(['id_produto','semana'])
    t = pd.read_csv(OUT/'teste_lightgbm.csv', parse_dates=['semana','alvo_semana'])
    groups = {pid:g.set_index('semana').vendas for pid,g in w.groupby('id_produto')}
    # Define intermittent products using training data only.
    selected = []
    alphas = {}
    for pid,s in groups.items():
        train = s[s.index < '2025-01-01']
        if train.eq(0).mean() >= .25:
            selected.append(pid)
        val = s[(s.index >= '2025-01-01') & (s.index < '2025-07-01')]
        alphas[pid] = min([.1,.2,.3], key=lambda a: np.mean([abs(y-croston(s[s.index<d],a)) for d,y in val.items()]))
    t['Croston'] = [croston(groups[r.id_produto][groups[r.id_produto].index < r.semana],alphas[r.id_produto]) for r in t.itertuples()]
    t['intermitente'] = t.id_produto.isin(selected)
    metrics=[]
    for scope, data in [('Todos',t),('Intermitentes',t[t.intermitente])]:
        for h,g in data.groupby('horizonte'):
            for method in ['Croston','LightGBM','Media movel','Sazonal']:
                err=(g.real-g[method]).abs()
                metrics.append(dict(grupo=scope,horizonte=h,metodo=method,n=len(g),MAE=err.mean(),WAPE_pct=100*err.sum()/g.real.abs().sum() if g.real.abs().sum() else np.nan))
    m=pd.DataFrame(metrics)
    future=[]
    for pid,s in groups.items():
        for h in range(1,5):
            future.append(dict(id_produto=pid,semana=s.index.max()+pd.Timedelta(weeks=h),horizonte=h,previsao=croston(s,alphas[pid]),alpha=alphas[pid],intermitente=pid in selected))
    t.to_csv(OUT/'teste_croston.csv',index=False)
    m.to_csv(OUT/'metricas_croston.csv',index=False)
    pd.DataFrame(future).to_csv(OUT/'previsao_croston.csv',index=False)
    g=m[(m.grupo=='Intermitentes') & (m.horizonte==1)]
    if not g.empty:
        ax=g.set_index('metodo').WAPE_pct.plot.bar(rot=0,title='WAPE - produtos intermitentes (1 semana)'); ax.set_ylabel('WAPE (%)'); plt.tight_layout(); plt.savefig(OUT/'comparacao_croston.png',dpi=150); plt.close()
    print('Produtos intermitentes (treino):',selected)
    print(m.round(3).to_string(index=False))
    print('Previsoes futuras:',len(future))

if __name__=='__main__': main()
