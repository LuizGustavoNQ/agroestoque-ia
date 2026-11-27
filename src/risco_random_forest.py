from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import precision_score, recall_score, f1_score, balanced_accuracy_score, average_precision_score, ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'data' / 'riscos'
FEATURES = ['saldo_final','dias_sem_venda','dias_ate_vencimento','vendas','media_4s','media_8s','frequencia_4s','frequencia_8s','vendas_lag_1','vendas_lag_4','dias_sem_estoque','mes_sin','mes_cos']

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (ROOT/'models').mkdir(exist_ok=True)
    w = pd.read_csv(ROOT/'data/processed/historico_semanal.csv',parse_dates=['semana']).sort_values(['id_produto','semana'])
    g = w.groupby('id_produto')
    # Previsao no fechamento da semana: quatro semanas seguintes.
    vendas = pd.concat([g.vendas.shift(-i) for i in range(1,5)],axis=1)
    perdas = pd.concat([g.perdas_vencimento.shift(-i) for i in range(1,5)],axis=1)
    w['fim_alvo'] = g.semana.shift(-4) + pd.Timedelta(days=6)
    w['risco_real'] = ((w.saldo_final.gt(0) & vendas.sum(axis=1).eq(0)) | perdas.sum(axis=1).gt(0)).astype(int)
    b = w[w.fim_alvo.notna() & w.media_8s.notna()].copy()
    # Nao permitir que os rotulos atravessem as fronteiras temporais.
    train = b[b.fim_alvo < '2025-01-01']
    val = b[(b.semana >= '2025-01-01') & (b.fim_alvo < '2025-07-01')]
    test = b[b.semana >= '2025-07-01'].copy()
    model = make_pipeline(SimpleImputer(strategy='median',add_indicator=True),RandomForestClassifier(n_estimators=300,max_depth=8,min_samples_leaf=5,class_weight='balanced',random_state=42,n_jobs=-1))
    model.fit(train[FEATURES],train.risco_real)
    def prob(df):
        return model.predict_proba(df[FEATURES])[:,list(model.classes_).index(1)]
    pv = prob(val)
    threshold = max(np.arange(.1,.91,.05),key=lambda t:f1_score(val.risco_real,pv>=t,zero_division=0))
    pt = prob(test)
    test['probabilidade_risco'] = pt
    test['alerta'] = (pt>=threshold).astype(int)
    baseline = (test.saldo_final.gt(0) & test.dias_sem_venda.ge(14)) | (test.dias_ate_vencimento.le(28) & test.saldo_final.gt(0))
    rows=[]
    for name,pred in [('Random Forest',test.alerta),('Regra simples',baseline)]:
        y=test.risco_real
        rows.append(dict(metodo=name,precisao=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),f1=f1_score(y,pred,zero_division=0),acuracia_balanceada=balanced_accuracy_score(y,pred),average_precision=average_precision_score(y,pt) if name=='Random Forest' else np.nan))
    metrics=pd.DataFrame(rows)
    metrics.to_csv(OUT/'metricas_random_forest.csv',index=False)
    test[['id_produto','descricao','semana','risco_real','probabilidade_risco','alerta']].to_csv(OUT/'teste_random_forest.csv',index=False)
    ConfusionMatrixDisplay.from_predictions(test.risco_real,test.alerta,labels=[0,1],display_labels=['Sem evento','Com evento'])
    plt.title('Random Forest - matriz de confusao (teste)'); plt.tight_layout(); plt.savefig(OUT/'matriz_confusao.png',dpi=150); plt.close()
    # Modelo operacional: reentreinar com todos os rotulos conhecidos.
    model.fit(b[FEATURES],b.risco_real)
    latest=w.groupby('id_produto').tail(1).copy()
    latest['probabilidade_risco']=prob(latest)
    latest['alerta']=(latest.probabilidade_risco>=threshold).astype(int)
    latest[['id_produto','descricao','semana','saldo_final','probabilidade_risco','alerta']].to_csv(OUT/'previsao_risco.csv',index=False)
    joblib.dump({'modelo':model,'features':FEATURES,'limiar':float(threshold)},ROOT/'models/random_forest.joblib')
    for name,df in [('Treino',train),('Validacao',val),('Teste',test)]: print(name,len(df),'registros;',int(df.risco_real.sum()),'eventos positivos')
    print('Limiar selecionado na validacao:',round(threshold,2)); print(metrics.to_string(index=False)); print('Alertas atuais:',latest.alerta.sum()); print('Arquivos gerados em',OUT)

if __name__=='__main__': main()
