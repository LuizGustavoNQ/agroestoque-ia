\# AgroEstoque IA



Sistema inteligente de gestão de estoque de insumos agrícolas desenvolvido para a disciplina de Sistemas Inteligentes Aplicados — UTFPR.



\## Objetivo



Desenvolver uma solução inteligente capaz de prever demandas, identificar produtos com baixo giro e recomendar compras de insumos agrícolas.



\## Tecnologias



\- Python

\- Pandas e NumPy

\- LightGBM

\- Scikit-learn

\- DEAP

\- Streamlit

\- Matplotlib e Plotly



\## Técnicas utilizadas ou planejadas



\- LightGBM — previsão de demanda.

\- Croston — previsão de demanda intermitente.

\- K-Means — agrupamento de produtos.

\- Random Forest — classificação de risco.

\- Algoritmo genético — otimização de compras.



\## Instalação



```bash

python -m venv .venv

```



Ativar o ambiente virtual no Windows:



```bash

.venv\\Scripts\\activate

```



Instalar as dependências:



```bash

python -m pip install -r requirements.txt

```



\## Execução



```bash

python src/gerar\_dados.py

python src/preprocessamento.py

python src/analise\_exploratoria.py

```



\## Base de dados



O projeto utiliza dados sintéticos que simulam três anos de operações de uma empresa de insumos agrícolas, contemplando 30 produtos, vendas, compras, estoque, fornecedores e sazonalidade.



\## Integrantes



\- Edson Junior Teles de Mattos

\- Luiz Gustavo Neckel Queiroz

\- Gustavo Kramer

\- Gustavo Bortolotto

\- Gabriel Teixeira

\- Eduardo



\## Status



Projeto acadêmico em desenvolvimento.

