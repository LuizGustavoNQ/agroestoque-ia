from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / 'data' / 'raw'
OUT = ROOT / 'data' / 'eda'
OUT.mkdir(parents=True, exist_ok=True)

def salvar(s, nome, titulo, ylabel, tipo='bar', xlabel=''):
    ax = s.plot(kind=tipo, figsize=(12, 5), grid=True)
    ax.set(title=titulo, ylabel=ylabel, xlabel=xlabel)
    if tipo == 'bar':
        ax.tick_params(axis='x', labelrotation=45)
    ax.figure.tight_layout()
    ax.figure.savefig(OUT / (nome + '.png'), dpi=150)
    plt.close(ax.figure)

def main():
    h = pd.read_csv(RAW/'historico_estoque.csv', parse_dates=['data'])
    p = pd.read_csv(RAW/'produtos.csv')
    w = pd.read_csv(ROOT/'data'/'processed'/'historico_semanal.csv', parse_dates=['semana'])
    h = h.merge(p[['id_produto','descricao','categoria','custo_unitario']], on='id_produto', validate='many_to_one')
    mensal = h.groupby(h.data.dt.to_period('M'))[['vendas','demanda_simulada']].sum()
    mensal.index = mensal.index.to_timestamp()
    salvar(mensal, '01_vendas_mensais', 'Vendas e demanda simulada por mês', 'Unidades', 'line', 'Mês')
    salvar(h.groupby('descricao').vendas.sum().nlargest(10), '02_top_produtos', 'Produtos mais vendidos', 'Unidades')
    salvar(h.groupby('categoria').vendas.sum().sort_values(ascending=False), '03_categorias', 'Vendas por categoria', 'Unidades')
    saz = h.groupby([h.data.dt.month,'categoria']).vendas.sum().unstack()/h.data.dt.year.nunique()
    salvar(saz, '04_sazonalidade', 'Vendas médias por mês do ano e categoria', 'Unidades', 'line', 'Mês do ano')
    resumo = h.groupby(['id_produto','descricao','categoria']).agg(vendas=('vendas','sum'), demanda=('demanda_simulada','sum'), vendas_perdidas=('vendas_perdidas_simuladas','sum'), perdas_vencimento=('perdas_vencimento','sum'), saldo_medio=('saldo_final','mean')).reset_index()
    zeros = w.groupby('id_produto').vendas.apply(lambda x: 100*x.eq(0).mean()).rename('pct_semanas_sem_vendas')
    resumo = resumo.merge(zeros,on='id_produto')
    resumo.to_csv(OUT/'indicadores_produtos.csv',index=False,encoding='utf-8-sig')
    salvar(resumo.set_index('descricao').pct_semanas_sem_vendas.nlargest(10),'05_demanda_intermitente','Produtos com mais semanas sem vendas','% de semanas')
    salvar(resumo.set_index('descricao').vendas_perdidas.nlargest(10),'06_vendas_perdidas','Demanda não atendida (simulada)','Unidades')
    salvar(resumo.set_index('descricao').perdas_vencimento.nlargest(10),'07_vencimentos','Perdas por vencimento','Unidades')
    print('Total vendido:', int(resumo.vendas.sum()))
    print('Demanda simulada:', int(resumo.demanda.sum()))
    print('Vendas perdidas simuladas:', int(resumo.vendas_perdidas.sum()))
    print('Unidades perdidas por vencimento:', int(resumo.perdas_vencimento.sum()))
    print('Produtos com 50% ou mais de semanas sem vendas:', int(resumo.pct_semanas_sem_vendas.ge(50).sum()))
    print('Arquivos gerados em', OUT)

if __name__ == '__main__':
    main()
