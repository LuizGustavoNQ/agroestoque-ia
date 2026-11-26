from pathlib import Path
from collections import deque
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
OUT = Path(__file__).resolve().parent.parent / 'data' / 'raw'
OUT.mkdir(parents=True, exist_ok=True)
DATES = pd.date_range('2023-01-01', '2025-12-31')
CATALOGO = {
'Sementes': ['Soja precoce','Soja tardia','Milho híbrido','Milho safrinha','Trigo','Aveia','Feijão','Sorgo'],
'Fertilizantes': ['Ureia 50 kg','NPK 08-20-20','NPK 04-14-08','KCl 50 kg','MAP 50 kg','Superfosfato','Calcário 50 kg','Sulfato de amônio'],
'Herbicidas': ['Glifosato 20 L','2,4-D 5 L','Atrazina 5 L','Clethodim 1 L','Dicamba 5 L'],
'Fungicidas': ['Azoxistrobina 5 L','Tebuconazol 5 L','Mancozebe 1 kg','Trifloxistrobina 1 L'],
'Inseticidas': ['Lambda-cialotrina 1 L','Imidacloprido 1 L','Acetamiprido 1 kg'],
'Outros': ['Adjuvante 1 L','Inoculante para soja']}
fornecedores = pd.DataFrame([{'id_fornecedor':i,'nome':f'Fornecedor {i:02d}','prazo_dias':int(RNG.integers(3,15)),'lote_minimo':int(RNG.choice([5,10,20]))} for i in range(1,7)])
produtos=[]
for categoria, nomes in CATALOGO.items():
    for nome in nomes:
        custo=round(float(RNG.uniform(35,500)),2)
        produtos.append({'id_produto':len(produtos)+1,'descricao':nome,'categoria':categoria,'id_fornecedor':int(RNG.integers(1,7)),'custo_unitario':custo,'preco_venda':round(custo*1.3,2),'volume_m3':round(float(RNG.uniform(.005,.08)),3),'validade_dias':int(RNG.choice([180,365,730])),'perfil_simulado':str(RNG.choice(['regular','sazonal','intermitente','baixo_giro'],p=[.3,.4,.2,.1])),'demanda_base':round(float(RNG.uniform(1,8)),2)})
produtos=pd.DataFrame(produtos)
clima=[]; calendario=[]
for d in DATES:
    m=d.month
    chuva=round(float(RNG.gamma(2,7)) if RNG.random()<.38 else 0,2)
    clima.append({'data':d,'precipitacao_mm':chuva,'temperatura_c':round(float(21+5*np.cos(2*np.pi*(m-1)/12)+RNG.normal(0,2)),2)})
    calendario.append({'data':d,'plantio_soja':int(m in [9,10,11]),'plantio_milho':int(m in [8,9,10,1,2]),'plantio_trigo':int(m in [4,5,6]),'colheita_soja':int(m in [2,3,4])})
clima=pd.DataFrame(clima); calendario=pd.DataFrame(calendario)
vendas=[]; compras=[]; historico=[]; estoque=[]
for p in produtos.itertuples(index=False):
    f=fornecedores.set_index('id_fornecedor').loc[p.id_fornecedor]
    lotes=deque(); pedidos=[]; seq=0; sem_venda=0
    def receber(d,q):
        global seq
        seq+=1
        lote=f'{p.id_produto:03d}-{seq:04d}'
        venc=d+pd.Timedelta(days=p.validade_dias)
        lotes.append([lote,q,venc]); return lote
    inicial=int(p.demanda_base*35)+20
    receber(DATES[0],inicial)
    saldo_inicial=inicial
    for d in DATES:
        saldo_abertura=sum(l[1] for l in lotes)
        perdas=0
        while lotes and lotes[0][2]<=d:
            perdas+=lotes.popleft()[1]
        entrada=0
        for pedido in pedidos[:]:
            if pedido[0]==d:
                receber(d,pedido[1]); entrada+=pedido[1]; pedidos.remove(pedido)
        m=d.month; nome=p.descricao.lower()
        pico=(m in [4,5,6] if any(x in nome for x in ['trigo','aveia']) else m in [1,2] if 'safrinha' in nome else m in [8,9,10,11])
        fator=(2.8 if pico else .45) if p.perfil_simulado=='sazonal' else (1.25 if pico else .85)
        demanda=int(RNG.poisson(p.demanda_base*fator))
        if p.perfil_simulado=='intermitente': demanda=int(RNG.poisson(p.demanda_base*5)) if RNG.random()<.15 else 0
        if p.perfil_simulado=='baixo_giro': demanda=int(RNG.poisson(.5)) if RNG.random()<.25 else 0
        saldo=sum(l[1] for l in lotes); vendido=min(demanda,saldo); restante=vendido
        while restante>0:
            l=lotes[0]; baixa=min(l[1],restante); l[1]-=baixa; restante-=baixa
            if l[1]==0: lotes.popleft()
        if vendido: vendas.append({'data':d,'id_produto':p.id_produto,'quantidade':vendido,'valor_total':round(vendido*p.preco_venda,2)})
        sem_venda=0 if vendido else sem_venda+1
        saldo=sum(l[1] for l in lotes)
        if saldo+sum(x[1] for x in pedidos)<p.demanda_base*12:
            minimo=int(f.lote_minimo); q=max(minimo,int(np.ceil(p.demanda_base*35/minimo))*minimo)
            chegada=d+pd.Timedelta(days=int(f.prazo_dias)); pedidos.append((chegada,q))
            compras.append({'data_pedido':d,'data_prevista_entrega':chegada,'id_produto':p.id_produto,'id_fornecedor':p.id_fornecedor,'quantidade':q,'custo_total':round(q*p.custo_unitario,2),'status':'recebido' if chegada<=DATES[-1] else 'pendente'})
        assert saldo==saldo_abertura+entrada-vendido-perdas
        historico.append({'data':d,'id_produto':p.id_produto,'saldo_abertura':saldo_abertura,'entradas':entrada,'vendas':vendido,'perdas_vencimento':perdas,'saldo_final':saldo,'demanda_simulada':demanda,'vendas_perdidas_simuladas':demanda-vendido,'dias_sem_venda':sem_venda,'dias_ate_vencimento':min([(l[2]-d).days for l in lotes],default=np.nan)})
    for l in lotes: estoque.append({'data_referencia':DATES[-1],'id_produto':p.id_produto,'lote':l[0],'saldo':l[1],'vencimento':l[2]})
for nome, df in {'produtos':produtos,'fornecedores':fornecedores,'vendas':pd.DataFrame(vendas),'compras':pd.DataFrame(compras),'estoque':pd.DataFrame(estoque),'historico_estoque':pd.DataFrame(historico),'clima':clima,'calendario_agricola':calendario}.items():
    df.to_csv(OUT/f'{nome}.csv',index=False,encoding='utf-8-sig'); print(f'{nome}.csv: {len(df):,} registros')
print(f'Arquivos gerados em {OUT}')
