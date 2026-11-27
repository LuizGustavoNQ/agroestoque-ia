from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--orcamento', type=float, default=20000)
    parser.add_argument('--capacidade', type=float, default=10, help='Espaco livre adicional em m3')
    args = parser.parse_args()
    if not np.isfinite([args.orcamento,args.capacidade]).all() or min(args.orcamento,args.capacidade)<0:
        parser.error('Orcamento e capacidade devem ser finitos e nao negativos.')
    root = Path(__file__).resolve().parent.parent
    raw = root/'data/raw'; prev = root/'data/previsoes'; out=root/'data/compras_sugeridas'; out.mkdir(parents=True,exist_ok=True)
    p=pd.read_csv(raw/'produtos.csv').merge(pd.read_csv(raw/'fornecedores.csv'),on='id_fornecedor')
    h=pd.read_csv(raw/'historico_estoque.csv',parse_dates=['data']); ref=h.data.max()
    saldo=h[h.data.eq(ref)].set_index('id_produto').saldo_final
    a=pd.read_csv(prev/'previsao_lightgbm.csv',parse_dates=['semana']); b=pd.read_csv(prev/'previsao_croston.csv',parse_dates=['semana'])
    f=a.merge(b,on=['id_produto','semana','horizonte'],suffixes=('_lgb','_croston'),validate='one_to_one')
    # Politica definida previamente, sem escolher pelo desempenho no teste.
    f['previsao']=np.where(f.intermitente,f.previsao_croston,f.previsao_lgb).clip(0)
    # Primeira semana pode ja ter dias observados: descartar esses dias proporcionalmente.
    f['dias_futuros']=((f.semana+pd.Timedelta(days=6)-ref).dt.days).clip(0,7)
    horizon=(f.semana.max()+pd.Timedelta(days=6)-ref).days
    pending=pd.read_csv(raw/'compras.csv',parse_dates=['data_prevista_entrega'])
    pending=pending[(pending.status=='pendente') & (pending.data_prevista_entrega>ref) & (pending.data_prevista_entrega<=ref+pd.Timedelta(days=horizon))]
    p['saldo']=p.id_produto.map(saldo).fillna(0)
    p['metodo']=np.where(p.id_produto.map(f.groupby('id_produto').intermitente.first()).fillna(False),'Croston','LightGBM')
    # Simulacao diaria: venda prevista distribuida uniformemente na semana; recebimentos no prazo.
    demand=np.zeros((len(p),horizon)); arrivals=demand.copy(); delivery=np.zeros(len(p),dtype=int)
    for i,r in enumerate(p.itertuples()):
        delivery[i]=max(0,int(r.prazo_dias)-1)
        for row in f[f.id_produto.eq(r.id_produto)].itertuples():
            for day in range(7):
                offset=(row.semana+pd.Timedelta(days=day)-ref).days-1
                if 0<=offset<horizon: demand[i,offset]=row.previsao/7
        for row in pending[pending.id_produto.eq(r.id_produto)].itertuples():
            arrivals[i,(row.data_prevista_entrega-ref).days-1]+=row.quantidade
    costs=p.custo_unitario.to_numpy(); volume=p.volume_m3.to_numpy(); lots=p.lote_minimo.to_numpy(dtype=int); margin=(p.preco_venda-p.custo_unitario).to_numpy(); stock=p.saldo.to_numpy(float)
    def losses(q):
        s=stock.copy(); lost=np.zeros(len(p))
        for d in range(horizon):
            s+=arrivals[:,d]+np.where(delivery==d,q,0)
            sold=np.minimum(s,demand[:,d]); lost+=demand[:,d]-sold; s-=sold
        return lost
    initial=losses(np.zeros(len(p)))
    upper=np.ceil(initial/lots).astype(int)
    # Precalcular beneficio por quantidade para tornar a busca rapida.
    gains=[]
    for i in range(len(p)):
        vals=[]
        for n in range(upper[i]+1):
            q=np.zeros(len(p)); q[i]=n*lots[i]; vals.append((initial[i]-losses(q)[i])*margin[i])
        gains.append(np.array(vals))
    unit_cost=costs*lots; unit_vol=volume*lots; rng=np.random.default_rng(42)
    def repair(x):
        x=np.clip(x,0,upper).astype(int)
        while x@unit_cost>args.orcamento+1e-8 or x@unit_vol>args.capacidade+1e-8:
            idx=np.flatnonzero(x); x[rng.choice(idx)]-=1
        return x
    def score(x):
        return sum(gains[i][n] for i,n in enumerate(x))-0.01*(x@unit_cost)
    zero=np.zeros(len(p),dtype=int); greedy=zero.copy()
    while True:
        options=[]
        for i in range(len(p)):
            if greedy[i]>=upper[i]: continue
            y=greedy.copy(); y[i]+=1
            delta=score(y)-score(greedy)
            if delta>0 and y@unit_cost<=args.orcamento+1e-8 and y@unit_vol<=args.capacidade+1e-8: options.append((delta/unit_cost[i],i))
        if not options: break
        greedy[max(options)[1]]+=1
    pop=[zero,greedy]+[repair(rng.integers(0,upper+1)) for _ in range(78)]
    history=[]
    for generation in range(100):
        pop.sort(key=score,reverse=True); history.append(score(pop[0])); nxt=[x.copy() for x in pop[:4]]
        def parent(): return max((pop[j] for j in rng.integers(0,len(pop),4)),key=score)
        while len(nxt)<80:
            x=np.where(rng.random(len(p))<.5,parent(),parent()); mask=rng.random(len(p))<.1; x[mask]+=rng.choice([-1,1],size=mask.sum()); nxt.append(repair(x))
        pop=nxt
    best=max(pop,key=score); q=best*lots; final=losses(q)
    p['demanda_prevista']=demand.sum(axis=1); p['compras_pendentes']=arrivals.sum(axis=1); p['quantidade_sugerida']=q; p['custo_sugerido']=q*costs; p['volume_sugerido']=q*volume; p['falta_sem_compra']=initial; p['falta_com_compra']=final
    cols=['id_produto','descricao','metodo','saldo','demanda_prevista','compras_pendentes','prazo_dias','lote_minimo','quantidade_sugerida','custo_sugerido','volume_sugerido','falta_sem_compra','falta_com_compra']
    p[cols].to_csv(out/'recomendacoes.csv',index=False)
    m=pd.DataFrame([dict(metodo=name,custo=float(x@unit_cost),volume=float(x@unit_vol),falta_prevista=float(losses(x*lots).sum()),objetivo=score(x)) for name,x in [('Sem compra',zero),('Guloso',greedy),('Genetico',best)]])
    m.to_csv(out/'comparacao_compras.csv',index=False); pd.DataFrame({'geracao':range(1,101),'objetivo':history}).to_csv(out/'evolucao_genetico.csv',index=False)
    plt.plot(range(1,101),history); plt.xlabel('Geracao'); plt.ylabel('Objetivo (R$ estimados)'); plt.title('Evolucao do algoritmo genetico'); plt.tight_layout(); plt.savefig(out/'evolucao_genetico.png',dpi=150); plt.close()
    assert q@costs<=args.orcamento+1e-8 and q@volume<=args.capacidade+1e-8
    print('Referencia:',ref.date(),'| Horizonte futuro:',horizon,'dias'); print(m.round(2).to_string(index=False)); print('Produtos sugeridos:',int((q>0).sum())); print('Arquivos em',out)

if __name__=='__main__': main()
