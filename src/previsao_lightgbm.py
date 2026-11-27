from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data' / 'processed'
OUT = ROOT / 'data' / 'previsoes'
MODELS = ROOT / 'models'
OUT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

def main():
    b = pd.read_csv(DATA/'base_previsao.csv', parse_dates=['semana']).sort_values(['id_produto','semana'])
    w = pd.read_csv(DATA/'historico_semanal.csv', parse_dates=['semana']).sort_values(['id_produto','semana'])
    cats = ['id_produto','categoria']
    for c in cats:
        b[c] = b[c].astype('category')
    features = [c for c in b if c not in ['semana','vendas','particao']]
    # Origem = inicio da semana, usando apenas dados de semanas anteriores.
    future = []
    for pid, g in w.groupby('id_produto'):
        g = g.sort_values('semana'); last = g.iloc[-1]; date = last.semana + pd.Timedelta(weeks=1)
        r = {'id_produto':pid,'categoria':last.categoria,'semana':date,'mes':date.month,'semana_ano':date.isocalendar().week,'mes_sin':np.sin(2*np.pi*date.month/12),'mes_cos':np.cos(2*np.pi*date.month/12)}
        for lag in [1,2,4,8,52]: r[f'vendas_lag_{lag}'] = g.vendas.iloc[-lag] if len(g)>=lag else np.nan
        for n in [4,8]:
            r[f'media_{n}s'] = g.vendas.tail(n).mean(); r[f'frequencia_{n}s'] = g.vendas.tail(n).gt(0).mean()
        for c in ['saldo_final','dias_sem_venda','dias_ate_vencimento','dias_sem_estoque','precipitacao_mm','temperatura_c']: r[c+'_anterior'] = last[c]
        future.append(r)
    f = pd.DataFrame(future)
    for c in cats: f[c] = pd.Categorical(f[c],categories=b[c].cat.categories)
    lookup = w.set_index(['id_produto','semana']).vendas
    def seasonal(df, dates):
        return lookup.reindex(pd.MultiIndex.from_arrays([df.id_produto.astype(int), dates-pd.Timedelta(weeks=52)])).to_numpy()
    results=[]; forecasts=[]; metrics=[]
    for h in range(1,5):
        d=b.copy(); d['alvo_semana']=d.semana+pd.Timedelta(weeks=h-1)
        d['real']=lookup.reindex(pd.MultiIndex.from_arrays([d.id_produto.astype(int),d.alvo_semana])).to_numpy()
        d['sazonal']=seasonal(d,d.alvo_semana)
        tr=d[d.alvo_semana.lt('2025-01-01') & d.real.notna()]
        va=d[d.semana.ge('2025-01-01') & d.alvo_semana.lt('2025-07-01') & d.real.notna()]
        te=d[d.semana.ge('2025-07-01') & d.real.notna() & d.sazonal.notna()].copy()
        candidates=[]
        for leaves in [15,31]:
            m=LGBMRegressor(n_estimators=250,learning_rate=.05,num_leaves=leaves,random_state=42,n_jobs=2,verbosity=-1)
            m.fit(tr[features],tr.real,categorical_feature=cats)
            candidates.append((np.abs(va.real-np.maximum(0,m.predict(va[features]))).mean(),leaves))
        _, leaves=min(candidates)
        m=LGBMRegressor(n_estimators=250,learning_rate=.05,num_leaves=leaves,random_state=42,n_jobs=2,verbosity=-1)
        trainval=d[d.alvo_semana.lt('2025-07-01') & d.real.notna()]
        m.fit(trainval[features],trainval.real,categorical_feature=cats)
        te['LightGBM']=np.maximum(0,m.predict(te[features])); te['Media movel']=te.media_4s; te['Sazonal']=te.sazonal
        # MASE: escala por produto, naive de uma semana, calculada apenas no treino.
        scale=w[w.semana.lt('2025-01-01')].groupby('id_produto').vendas.apply(lambda s:s.diff().abs().mean())
        denom=te.id_produto.astype(int).map(scale).replace(0,np.nan)
        for method in ['LightGBM','Media movel','Sazonal']:
            err=(te.real-te[method]).abs()
            metrics.append({'horizonte':h,'metodo':method,'n':len(te),'MAE':err.mean(),'MASE':(err/denom).mean(),'WAPE_pct':100*err.sum()/te.real.abs().sum() if te.real.abs().sum() else np.nan})
        te['horizonte']=h; results.append(te[['id_produto','semana','alvo_semana','horizonte','real','LightGBM','Media movel','Sazonal']])
        # Modelo operacional: apos a avaliacao, aprende com todo o historico disponivel.
        all_known=d[d.real.notna()]; m.fit(all_known[features],all_known.real,categorical_feature=cats)
        joblib.dump({'modelo':m,'features':features,'horizonte':h},MODELS/f'lightgbm_h{h}.joblib')
        forecasts.append(pd.DataFrame({'id_produto':f.id_produto.astype(int),'semana':f.semana+pd.Timedelta(weeks=h-1),'horizonte':h,'previsao':np.maximum(0,m.predict(f[features]))}))
    met=pd.DataFrame(metrics); res=pd.concat(results,ignore_index=True); pred=pd.concat(forecasts,ignore_index=True)
    met.to_csv(OUT/'metricas_lightgbm.csv',index=False); res.to_csv(OUT/'teste_lightgbm.csv',index=False); pred.to_csv(OUT/'previsao_lightgbm.csv',index=False)
    ax=met[met.horizonte.eq(1)].set_index('metodo').WAPE_pct.plot.bar(rot=0,title='Erro WAPE - horizonte de uma semana'); ax.set_ylabel('WAPE (%)'); plt.tight_layout(); plt.savefig(OUT/'comparacao_lightgbm.png',dpi=150); plt.close()
    print(met.round(3).to_string(index=False)); print('\nPrevisoes futuras:',len(pred)); print('Arquivos gerados em',OUT)
    print('Nota: alvo = vendas realizadas; demanda perdida nao incluida. Ultima semana parcial descartada.')

if __name__=='__main__': main()
