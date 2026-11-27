from pathlib import Path
import sys, subprocess
import pandas as pd
import streamlit as st
import plotly.express as px

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
st.set_page_config(page_title='AgroEstoque IA', page_icon='🌱', layout='wide')

def read(path):
    p = DATA / path
    if not p.exists():
        st.error(f'Arquivo ausente: {p}. Execute os scripts de preparação e treinamento antes de abrir o painel.')
        st.stop()
    return pd.read_csv(p)

def money(x):
    return 'R$ ' + f'{x:,.2f}'.replace(',', '@').replace('.', ',').replace('@', '.')

def table(df):
    st.dataframe(df, hide_index=True, use_container_width=True)

def chart(df, x, y, color=None, kind='bar'):
    fig = (px.bar if kind=='bar' else px.line)(df, x=x, y=y, color=color, template='plotly_white', **({'barmode':'group'} if kind=='bar' else {'markers':True}))
    st.plotly_chart(fig, use_container_width=True)

st.title('🌱 AgroEstoque IA')
st.caption('Gestão inteligente de insumos agrícolas | MVP acadêmico | Dados sintéticos de 2023–2025')
page = st.sidebar.radio('Navegação', ['Visão geral','Previsão de vendas','Perfis de produtos','Risco de estoque','Sugestão de compras','Avaliação dos modelos'])
st.sidebar.info('Cenário simulado. As recomendações apoiam a decisão humana e não executam compras.')
if page == 'Sugestão de compras':
    st.header('Otimização de compras')
    with st.form('otimizacao'):
        budget=st.number_input('Orçamento (R$)', min_value=0., value=20000., step=1000.)
        capacity=st.number_input('Espaço adicional (m³)', min_value=0., value=10., step=1.)
        run=st.form_submit_button('Executar algoritmo genético')
    if run:
        with st.spinner('Calculando recomendações...'):
            result=subprocess.run([sys.executable,str(ROOT/'src'/'algoritmo_genetico.py'),'--orcamento',str(budget),'--capacidade',str(capacity)],cwd=ROOT,capture_output=True,text=True)
        if result.returncode:
            st.error('Falha na execução.'); st.code(result.stderr)
        else:
            st.session_state['cenario']=(budget,capacity); st.success('Recomendações atualizadas.')
    if 'cenario' in st.session_state:
        b,c=st.session_state['cenario']; st.caption(f'Última execução nesta sessão: {money(b)} | {c:g} m³')
    else: st.caption('Resultados da última execução salva em disco. Execute acima para confirmar as restrições utilizadas.')
    rec=read('compras_sugeridas/recomendacoes.csv'); comp=read('compras_sugeridas/comparacao_compras.csv'); hist=read('compras_sugeridas/evolucao_genetico.csv')
    sel=rec[rec.quantidade_sugerida>0]
    a,b,c=st.columns(3); a.metric('Custo recomendado',money(sel.custo_sugerido.sum())); b.metric('Produtos para comprar',len(sel)); c.metric('Volume adicional',f'{sel.volume_sugerido.sum():.2f} m³')
    table(sel); st.download_button('Exportar recomendações',sel.to_csv(index=False).encode('utf-8-sig'),'recomendacoes.csv','text/csv')
    chart(comp,'metodo','falta_prevista'); chart(hist,'geracao','objetivo',kind='line'); table(comp)
    st.caption('Benefícios estimados a partir das previsões de vendas; não são economias observadas.')
elif page == 'Visão geral':
    p=read('agrupamentos/produtos_agrupados.csv'); r=read('riscos/previsao_risco.csv'); c=read('compras_sugeridas/recomendacoes.csv')
    a,b,d,e=st.columns(4); a.metric('Produtos',len(p)); b.metric('Unidades vendidas',f'{p.vendas.sum():,}'); d.metric('Demanda não atendida',f'{p.vendas_perdidas.sum():,}'); e.metric('Perdas por vencimento',f'{p.perdas_vencimento.sum():,}')
    st.subheader('Vendas por categoria'); chart(p.groupby('categoria',as_index=False).vendas.sum(),'categoria','vendas')
    st.subheader('Alertas experimentais'); table(r[r.alerta==1]); st.subheader('Compras sugeridas'); table(c[c.quantidade_sugerida>0])
elif page == 'Previsão de vendas':
    p=read('agrupamentos/produtos_agrupados.csv'); l=read('previsoes/previsao_lightgbm.csv'); c=read('previsoes/previsao_croston.csv')
    name=st.selectbox('Produto',p.descricao.tolist()); pid=p.loc[p.descricao==name,'id_produto'].iloc[0]
    f=pd.concat([l.assign(metodo='LightGBM'),c.assign(metodo='Croston')]); f=f[f.id_produto==pid].sort_values('semana')
    st.subheader('Previsões para quatro semanas'); chart(f,'semana','previsao','metodo',kind='line'); table(f[['semana','horizonte','metodo','previsao']]); st.caption('Previsão de vendas realizadas, não da demanda total. Primeira semana pode sobrepor o fim do histórico.')
elif page == 'Perfis de produtos':
    p=read('agrupamentos/produtos_agrupados.csv'); p['grupo']=p.grupo.astype(str)
    st.header('K-Means'); chart(p.groupby('grupo',as_index=False).id_produto.count(),'grupo','id_produto'); st.plotly_chart(px.scatter(p,x='pct_semanas_sem_vendas',y='vendas',color='grupo',hover_name='descricao'),use_container_width=True); table(p)
    st.caption('Agrupamento descritivo do histórico completo, não uma previsão de risco.')
elif page == 'Risco de estoque':
    r=read('riscos/previsao_risco.csv').sort_values('probabilidade_risco',ascending=False)
    st.header('Random Forest'); st.warning('Modelo experimental com baixo desempenho na identificação de eventos raros. Os alertas exigem conferência humana.')
    only=st.checkbox('Mostrar apenas alertas'); table(r[r.alerta==1] if only else r); chart(r,'descricao','probabilidade_risco'); st.caption('Escore de risco do modelo; não necessariamente uma probabilidade calibrada.')
else:
    st.header('Avaliação experimental')
    a=read('previsoes/metricas_lightgbm.csv'); b=read('previsoes/metricas_croston.csv'); c=read('agrupamentos/metricas_kmeans.csv'); d=read('riscos/metricas_random_forest.csv')
    st.subheader('LightGBM e referências'); chart(a,'horizonte','WAPE_pct','metodo'); table(a)
    st.subheader('Croston'); table(b); st.subheader('K-Means'); table(c); st.subheader('Random Forest'); table(d)
    st.caption('Resultados de dados sintéticos; não comprovam desempenho em produção.')
