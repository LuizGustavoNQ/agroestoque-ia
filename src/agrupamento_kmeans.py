from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import joblib


def main():
    raiz = Path(__file__).resolve().parent.parent
    entrada = raiz / 'data/eda/indicadores_produtos.csv'
    saida = raiz / 'data/agrupamentos'
    saida.mkdir(parents=True, exist_ok=True)
    modelos = raiz / 'models'
    modelos.mkdir(exist_ok=True)
    df = pd.read_csv(entrada)
    variaveis = ['vendas', 'saldo_medio', 'pct_semanas_sem_vendas',
                 'vendas_perdidas', 'perdas_vencimento']
    X = df[variaveis].astype(float)
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError('Indicadores possuem valores ausentes ou infinitos.')
    scaler = StandardScaler()
    Z = scaler.fit_transform(X)
    resultados = []
    for k in range(2, min(7, len(df))):
        modelo = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = modelo.fit_predict(Z)
        resultados.append({'k': k, 'silhueta': silhouette_score(Z, labels), 'inercia': modelo.inertia_})
    metricas = pd.DataFrame(resultados)
    k = int(metricas.loc[metricas.silhueta.idxmax(), 'k'])
    modelo = KMeans(n_clusters=k, random_state=42, n_init=20)
    df['grupo'] = modelo.fit_predict(Z)
    perfil = df.groupby('grupo')[variaveis].mean()
    perfil.insert(0, 'quantidade_produtos', df.groupby('grupo').size())
    df.to_csv(saida / 'produtos_agrupados.csv', index=False, encoding='utf-8-sig')
    perfil.to_csv(saida / 'perfil_grupos.csv', encoding='utf-8-sig')
    metricas.to_csv(saida / 'metricas_kmeans.csv', index=False)
    joblib.dump({'modelo': modelo, 'scaler': scaler, 'variaveis': variaveis}, modelos / 'kmeans.joblib')
    pca = PCA(n_components=2)
    pontos = pca.fit_transform(Z)
    fig, ax = plt.subplots(figsize=(10, 6))
    for g in sorted(df.grupo.unique()):
        mask = df.grupo.to_numpy() == g
        ax.scatter(pontos[mask, 0], pontos[mask, 1], label=f'Grupo {g}', s=65)
        for i in np.flatnonzero(mask):
            ax.annotate(str(df.iloc[i]['id_produto']), pontos[i], xytext=(4,4), textcoords='offset points', fontsize=8)
    ax.set(xlabel='Componente principal 1', ylabel='Componente principal 2', title='Agrupamento dos produtos - K-Means (PCA)')
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(saida / 'agrupamento_kmeans.png', dpi=150); plt.close(fig)
    print(metricas.to_string(index=False))
    print(f'\nNumero de grupos selecionado: {k}')
    print(f'Produtos agrupados: {len(df)}')
    print(perfil.round(2).to_string())
    print(f'\nArquivos gerados em {saida}')

if __name__ == '__main__':
    main()
