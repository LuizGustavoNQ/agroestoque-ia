from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / 'data' / 'raw'
OUT = ROOT / 'data' / 'processed'
OUT.mkdir(parents=True, exist_ok=True)

def ler(nome, datas=(), chave=()):
    df = pd.read_csv(RAW / f'{nome}.csv', parse_dates=list(datas))
    n = len(df)
    df = df.drop_duplicates()
    if chave and df.duplicated(list(chave)).any():
        raise ValueError(f'Chaves duplicadas em {nome}')
    print(f'{nome}: {len(df)} registros; {n-len(df)} duplicatas removidas; {df.isna().sum().sum()} valores ausentes')
    return df

def main():
    p = ler('produtos', chave=['id_produto'])
    f = ler('fornecedores', chave=['id_fornecedor'])
    v = ler('vendas', ['data'], ['data','id_produto'])
    c = ler('compras', ['data_pedido','data_prevista_entrega'])
    e = ler('estoque', ['data_referencia','vencimento'], ['lote'])
    h = ler('historico_estoque', ['data'], ['data','id_produto'])
    clima = ler('clima', ['data'], ['data'])
    cal = ler('calendario_agricola', ['data'], ['data'])
    for df in [v,c,e,h]:
        if not df.id_produto.isin(p.id_produto).all():
            raise ValueError('Produto inexistente')
    if h.drop(columns=['dias_ate_vencimento']).isna().any().any():
        raise ValueError('Dados obrigatorios ausentes no historico')
    if not (h.saldo_abertura+h.entradas-h.vendas-h.perdas_vencimento == h.saldo_final).all():
        raise ValueError('Saldo inconsistente')
    if (h[['saldo_final','vendas','entradas','perdas_vencimento']] < 0).any().any():
        raise ValueError('Quantidade negativa')
    esperado = pd.MultiIndex.from_product([p.id_produto, pd.date_range(h.data.min(),h.data.max())])
    if not esperado.difference(pd.MultiIndex.from_frame(h[['id_produto','data']])).empty:
        raise ValueError('Historico diario incompleto')
    h = h.merge(v[['data','id_produto','quantidade']], on=['data','id_produto'], how='left', validate='one_to_one')
    h['quantidade'] = h.quantidade.fillna(0)
    if not h.quantidade.eq(h.vendas).all():
        raise ValueError('Vendas divergentes do historico')
    h = h.sort_values(['id_produto','data'])
    h['semana'] = h.data - pd.to_timedelta(h.data.dt.dayofweek, unit='D')
    h['sem_estoque'] = h.saldo_final.eq(0).astype(int)
    h = h.merge(clima,on='data',validate='many_to_one').merge(cal,on='data',validate='many_to_one')
    w = h.groupby(['id_produto','semana'],as_index=False).agg(
        dias=('data','size'), vendas=('vendas','sum'), saldo_final=('saldo_final','last'),
        dias_sem_venda=('dias_sem_venda','last'), dias_ate_vencimento=('dias_ate_vencimento',lambda x:x.iloc[-1]),
        dias_sem_estoque=('sem_estoque','sum'), precipitacao_mm=('precipitacao_mm','sum'),
        temperatura_c=('temperatura_c','mean'), perdas_vencimento=('perdas_vencimento','sum'))
    w = w[w.dias.eq(7)].sort_values(['id_produto','semana']).copy()
    g = w.groupby('id_produto')
    for lag in [1,2,4,8,52]:
        w[f'vendas_lag_{lag}'] = g.vendas.shift(lag)
    for janela in [4,8]:
        w[f'media_{janela}s'] = g.vendas.transform(lambda s:s.shift(1).rolling(janela).mean())
        w[f'frequencia_{janela}s'] = g.vendas.transform(lambda s:s.shift(1).gt(0).astype(float).where(s.shift(1).notna()).rolling(janela).mean())
    for col in ['saldo_final','dias_sem_venda','dias_ate_vencimento','dias_sem_estoque','precipitacao_mm','temperatura_c']:
        w[col+'_anterior'] = g[col].shift(1)
    w['mes'] = w.semana.dt.month
    w['semana_ano'] = w.semana.dt.isocalendar().week.astype(int)
    w['mes_sin'] = np.sin(2*np.pi*w.mes/12)
    w['mes_cos'] = np.cos(2*np.pi*w.mes/12)
    w = w.merge(p[['id_produto','categoria','descricao','custo_unitario','volume_m3','id_fornecedor']],on='id_produto',validate='many_to_one').merge(f[['id_fornecedor','prazo_dias','lote_minimo']],on='id_fornecedor',validate='many_to_one')
    features = ['id_produto','categoria','mes','semana_ano','mes_sin','mes_cos','vendas_lag_1','vendas_lag_2','vendas_lag_4','vendas_lag_8','vendas_lag_52','media_4s','media_8s','frequencia_4s','frequencia_8s','saldo_final_anterior','dias_sem_venda_anterior','dias_ate_vencimento_anterior','dias_sem_estoque_anterior','precipitacao_mm_anterior','temperatura_c_anterior']
    treino = w.dropna(subset=['vendas_lag_8'])[ ['semana']+features+['vendas'] ].copy()
    treino['particao'] = np.select([treino.semana < '2025-01-01',treino.semana < '2025-07-01'],['treino','validacao'],default='teste')
    # NaN no vencimento significa ausencia de lote; lag anual pode nao existir.
    w.to_csv(OUT/'historico_semanal.csv',index=False,encoding='utf-8-sig')
    treino.to_csv(OUT/'base_previsao.csv',index=False,encoding='utf-8-sig')
    p.merge(f,on='id_fornecedor',validate='many_to_one').drop(columns=['perfil_simulado','demanda_base']).to_csv(OUT/'cadastro_produtos.csv',index=False,encoding='utf-8-sig')
    print('\nSemanas completas:',len(w),'registros produto-semana')
    print('Base de previsao:',len(treino),'registros')
    print(treino.particao.value_counts().to_string())
    print('Arquivos gerados em',OUT)

if __name__ == '__main__':
    main()
