# -*- coding: utf-8 -*-
"""
Projeto de Business Intelligence e Analytics - Fase 2
Cliente: e-commerce nacional (dados: vendas.csv, 2024)

Pipeline completo:
1. Coleta dos dados brutos
2. Perfil de qualidade dos dados
3. ETL (limpeza, padronizacao, validacao)
4. Modelagem dimensional (Data Warehouse em esquema estrela)
5. Catalogo de KPIs
6. Dashboards (visualizacoes)
7. Analytics preditivo (previsao de faturamento e modelos de regressao)
8. Validacao e persistencia dos resultados

Uso:  python pipeline_fase2.py
Saidas: pasta dados/ (CSVs tratados e esquema estrela), dashboards/ (PNG),
        resultados/resultados.json (KPIs e metricas)
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENTRADA = os.path.join(RAIZ, 'dados', 'vendas.csv')
DIR_DADOS = os.path.join(RAIZ, 'dados')
DIR_DASH = os.path.join(RAIZ, 'dashboards')
DIR_RES = os.path.join(RAIZ, 'resultados')
for d in (DIR_DADOS, DIR_DASH, DIR_RES):
    os.makedirs(d, exist_ok=True)

sns.set_theme(style='whitegrid')
plt.rcParams.update({'figure.dpi': 110, 'font.size': 11, 'axes.titlesize': 13,
                     'axes.titleweight': 'bold'})

COR_PRINCIPAL = '#1f4e79'
COR_SECUNDARIA = '#c9a227'


def brl(v):
    """Formata numero como moeda brasileira (R$)."""
    s = f'{v:,.2f}'.replace(',', 'X').replace('.', ',').replace('X', '.')
    return f'R$ {s}'


def salvar(fig, nome):
    fig.savefig(os.path.join(DIR_DASH, nome), bbox_inches='tight')
    plt.close(fig)
    print(f'  dashboard salvo: {nome}')


# ================================================================ 1. COLETA
print('1. Coleta dos dados brutos')
bruto = pd.read_csv(ENTRADA, sep=';')
print(f'   {bruto.shape[0]} registros x {bruto.shape[1]} atributos')

# ================================================== 2. PERFIL DE QUALIDADE
print('2. Perfil de qualidade dos dados (antes do ETL)')
qualidade = {}
qualidade['registros'] = int(bruto.shape[0])
qualidade['nulos'] = int(bruto.isna().sum().sum())
qualidade['ids_duplicados'] = int(bruto['ID_Venda'].duplicated().sum())
vt_txt = bruto['Valor_Total'].str.replace(',', '.', regex=False).astype(float)
qualidade['valor_total_negativo'] = int((vt_txt < 0).sum())
qualidade['valor_total_sem_frete'] = int((
    vt_txt - (bruto['Quantidade'] * bruto['Preco_Unitario']
              .str.replace(',', '.', regex=False).astype(float)
              + bruto['Desconto'].str.replace(',', '.', regex=False).astype(float)
              )).abs().gt(0.05).sum())
print('   ', qualidade)

# ================================================================ 3. ETL
print('3. ETL - limpeza, padronizacao e validacao')
df = bruto.copy()

# 3a. Padronizacao numerica (virgula -> ponto decimal)
for c in ['Preco_Unitario', 'Valor_Total', 'Desconto', 'Frete']:
    df[c] = df[c].str.replace(',', '.', regex=False).astype(float)
df['Data'] = pd.to_datetime(df['Data'])

# 3b. Padronizacao textual (acentuacao correta de cidades, categorias e produtos)
CIDADES = {'Sao Paulo': 'São Paulo', 'Brasilia': 'Brasília',
           'Florianopolis': 'Florianópolis'}
CATEGORIAS = {'Casa e Decoracao': 'Casa e Decoração',
              'Eletroportateis': 'Eletroportáteis'}
PRODUTOS = {'Carrinho de Bebe': 'Carrinho de Bebê',
            'Patinete Eletrico': 'Patinete Elétrico',
            'Relogio Inteligente': 'Relógio Inteligente',
            'Sofa-Cama': 'Sofá-Cama',
            'Tenis Esportivo': 'Tênis Esportivo'}
df['Cidade'] = df['Cidade'].str.strip().str.title().replace(CIDADES)
df['Categoria_Produto'] = df['Categoria_Produto'].str.strip().replace(CATEGORIAS)
df['Produto'] = df['Produto'].str.strip().replace(PRODUTOS)

# 3c. Classificacao das devolucoes (valor total negativo)
df['Flag_Devolucao'] = df['Valor_Total'] < 0

# 3d. Regra de negocio auditavel da receita
df['Receita_Bruta'] = df['Valor_Total'] + df['Frete']

# 3e. Tratamento dos IDs duplicados: chave substituta unica + flag
df['ID_Duplicado'] = df['ID_Venda'].duplicated(keep=False)
df['ID_Venda_SK'] = range(1, len(df) + 1)

# 3f. Validacao da regra de calculo: Valor_Total = Qtd x Preco - Desconto
esperado = df['Quantidade'] * df['Preco_Unitario'] - df['Desconto']
validos = (df['Valor_Total'] - esperado).abs() <= 0.05
assert validos.all(), 'Regra de calculo do Valor_Total nao validada!'
print(f'   regra Valor_Total = Qtd x Preco - Desconto validada em {validos.sum()} registros')
df.to_csv(os.path.join(DIR_DADOS, 'vendas_limpo.csv'), sep=';', index=False)

# ================================================ 4. DATA WAREHOUSE (ESTRELA)
print('4. Data Warehouse - modelo dimensional em esquema estrela')
dim_tempo = pd.DataFrame({'Data': pd.date_range(df['Data'].min(), df['Data'].max())})
dim_tempo['ID_Tempo'] = range(1, len(dim_tempo) + 1)
dim_tempo['Ano'] = dim_tempo['Data'].dt.year
dim_tempo['Mes'] = dim_tempo['Data'].dt.month
dim_tempo['Nome_Mes'] = dim_tempo['Data'].dt.strftime('%B')
dim_tempo['Dia_Semana'] = dim_tempo['Data'].dt.strftime('%A')

dim_produto = (df[['Produto', 'Categoria_Produto']].drop_duplicates()
               .sort_values('Produto').reset_index(drop=True))
dim_produto['ID_Produto'] = range(1, len(dim_produto) + 1)

dim_cliente = (df[['Codigo_Cliente']].drop_duplicates()
               .sort_values('Codigo_Cliente').reset_index(drop=True))
dim_cliente['ID_Cliente'] = range(1, len(dim_cliente) + 1)

dim_localidade = (df[['Cidade', 'Estado']].drop_duplicates()
                  .sort_values(['Estado', 'Cidade']).reset_index(drop=True))
dim_localidade['ID_Localidade'] = range(1, len(dim_localidade) + 1)

dim_pagamento = (df[['Forma_Pagamento']].drop_duplicates()
                 .sort_values('Forma_Pagamento').reset_index(drop=True))
dim_pagamento['ID_Pagamento'] = range(1, len(dim_pagamento) + 1)

fato = (df.merge(dim_tempo[['Data', 'ID_Tempo']], on='Data')
          .merge(dim_produto, on=['Produto', 'Categoria_Produto'])
          .merge(dim_cliente, on='Codigo_Cliente')
          .merge(dim_localidade, on=['Cidade', 'Estado'])
          .merge(dim_pagamento, on='Forma_Pagamento'))
fato_vendas = fato[['ID_Venda_SK', 'ID_Venda', 'ID_Tempo', 'ID_Cliente',
                    'ID_Produto', 'ID_Localidade', 'ID_Pagamento', 'Quantidade',
                    'Preco_Unitario', 'Desconto', 'Frete', 'Valor_Total',
                    'Receita_Bruta', 'Flag_Devolucao', 'ID_Duplicado']]

for nome, tabela in [('dim_tempo', dim_tempo), ('dim_produto', dim_produto),
                     ('dim_cliente', dim_cliente),
                     ('dim_localidade', dim_localidade),
                     ('dim_pagamento', dim_pagamento),
                     ('fato_vendas', fato_vendas)]:
    tabela.to_csv(os.path.join(DIR_DADOS, f'{nome}.csv'), sep=';', index=False)
    print(f'   {nome}: {len(tabela)} linhas')

# ================================================================= 5. KPIs
print('5. Catalogo de KPIs')
vendas = df[~df['Flag_Devolucao']].copy()
devol = df[df['Flag_Devolucao']].copy()
faturamento = vendas['Receita_Bruta'].sum()
receita_mercadoria = vendas['Valor_Total'].sum()
kpi = {
    'faturamento_bruto': round(float(faturamento), 2),
    'receita_mercadoria': round(float(receita_mercadoria), 2),
    'total_frete': round(float(vendas['Frete'].sum()), 2),
    'total_descontos': round(float(vendas['Desconto'].sum()), 2),
    'num_vendas': int(len(vendas)),
    'itens_vendidos': int(vendas['Quantidade'].sum()),
    'ticket_medio': round(float(vendas['Receita_Bruta'].mean()), 2),
    'valor_medio_item': round(float(vendas['Valor_Total'].sum() / vendas['Quantidade'].sum()), 2),
    'clientes_unicos': int(vendas['Codigo_Cliente'].nunique()),
    'produtos_unicos': int(vendas['Produto'].nunique()),
    'devolucoes_qtd': int(len(devol)),
    'devolucoes_valor': round(float(devol['Valor_Total'].sum()), 2),
    'taxa_devolucao_pct': round(float(len(devol) / len(df) * 100), 2),
    'participacao_frete_pct': round(float(vendas['Frete'].sum() / faturamento * 100), 2),
}

por_categoria = (vendas.groupby('Categoria_Produto')['Receita_Bruta']
                 .sum().sort_values(ascending=False))
por_estado = (vendas.groupby('Estado')['Receita_Bruta']
              .sum().sort_values(ascending=False))
por_pagamento = (vendas.groupby('Forma_Pagamento')['Receita_Bruta']
                 .sum().sort_values(ascending=False))
top_produtos = (vendas.groupby('Produto')['Receita_Bruta']
                .sum().sort_values(ascending=False))
mensal = (vendas.set_index('Data').resample('MS')['Receita_Bruta']
          .sum().round(2))
mensal.index = mensal.index.strftime('%Y-%m')

kpi['categoria_top'] = str(por_categoria.index[0])
kpi['participacao_top_categoria_pct'] = round(
    float(por_categoria.iloc[0] / faturamento * 100), 2)
kpi['estado_top'] = str(por_estado.index[0])
kpi['melhor_mes'] = str(mensal.idxmax())
kpi['faturamento_melhor_mes'] = float(mensal.max())
kpi['pior_mes'] = str(mensal.idxmin())
kpi['faturamento_pior_mes'] = float(mensal.min())

print(f"   Faturamento bruto: {brl(faturamento)}")
print(f"   Ticket medio: {brl(kpi['ticket_medio'])} | Devolucoes: {kpi['devolucoes_qtd']} ({kpi['taxa_devolucao_pct']}%)")

# ============================================================ 6. DASHBOARDS
print('6. Dashboards')

# D1 - Faturamento mensal com tendencia
fig, ax = plt.subplots(figsize=(10, 4.5))
x = np.arange(1, len(mensal) + 1)
ax.plot(mensal.index, mensal.values / 1e3, marker='o', color=COR_PRINCIPAL,
        lw=2, label='Faturamento mensal')
coef = np.polyfit(x, mensal.values, 1)
ax.plot(mensal.index, np.polyval(coef, x) / 1e3, '--', color=COR_SECUNDARIA,
        lw=2, label=f'Tendência ({brl(coef[0])}/mês)')
ax.set_title('Faturamento mensal - 2024 (receita bruta, em R$ mil)')
ax.set_ylabel('R$ mil')
ax.tick_params(axis='x', rotation=45)
ax.legend()
salvar(fig, 'd1_faturamento_mensal.png')

# D2 - Receita por categoria
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.barh(por_categoria.index[::-1], por_categoria.values[::-1] / 1e3,
        color=COR_PRINCIPAL)
ax.set_title('Receita por categoria de produto - 2024')
ax.set_xlabel('R$ mil')
for i, v in enumerate(por_categoria.values[::-1]):
    ax.text(v / 1e3 + 20, i, brl(v), va='center', fontsize=9)
salvar(fig, 'd2_receita_categoria.png')

# D3 - Top 10 produtos
fig, ax = plt.subplots(figsize=(9, 4.5))
tp = top_produtos.head(10)
ax.barh(tp.index[::-1], tp.values[::-1] / 1e3, color=COR_PRINCIPAL)
ax.set_title('Top 10 produtos por receita - 2024')
ax.set_xlabel('R$ mil')
salvar(fig, 'd3_top10_produtos.png')

# D4 - Receita por estado
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(por_estado.index, por_estado.values / 1e3, color=COR_PRINCIPAL)
ax.set_title('Receita por unidade federativa - 2024')
ax.set_ylabel('R$ mil')
salvar(fig, 'd4_receita_estado.png')

# D5 - Formas de pagamento
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
axes[0].pie(por_pagamento.values, labels=por_pagamento.index, autopct='%1.1f%%',
            colors=sns.color_palette('Blues_r', len(por_pagamento)),
            startangle=90)
axes[0].set_title('Receita por forma de pagamento')
qtd_pag = vendas.groupby('Forma_Pagamento')['ID_Venda'].count()
axes[1].bar(qtd_pag.index, qtd_pag.values, color=COR_SECUNDARIA)
axes[1].set_title('Número de vendas por forma de pagamento')
axes[1].tick_params(axis='x', rotation=20)
fig.tight_layout()
salvar(fig, 'd5_formas_pagamento.png')

# D6 - Sazonalidade: receita por dia da semana
nomes_dias = ['Seg', 'Ter', 'Qua', 'Qui', 'Sex', 'Sab', 'Dom']
por_dia = vendas.groupby(vendas['Data'].dt.dayofweek)['Receita_Bruta'].sum()
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.bar(nomes_dias, por_dia.reindex(range(7)).values / 1e3, color=COR_PRINCIPAL)
ax.set_title('Receita por dia da semana - 2024')
ax.set_ylabel('R$ mil')
salvar(fig, 'd6_dia_semana.png')

# D7 - Devolucoes por categoria
dev_cat = devol.groupby('Categoria_Produto')['Valor_Total'].sum().abs() \
    .sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.barh(dev_cat.index[::-1], dev_cat.values[::-1] / 1e3, color='#a33')
ax.set_title(f'Devoluções por categoria – 2024 (total {brl(devol["Valor_Total"].sum())})')
ax.set_xlabel('R$ mil')
salvar(fig, 'd7_devolucoes.png')

# ================================================ 7. ANALYTICS PREDITIVO
print('7. Analytics preditivo')

# 7a. Previsao do faturamento mensal de 2025 (tendencia + sazonalidade)
serie = mensal.values.astype(float)
t = np.arange(1, len(serie) + 1).reshape(-1, 1)
modelo_tend = LinearRegression().fit(t, serie)
tend = modelo_tend.predict(t)
indices_saz = serie / tend
t_fut = np.arange(len(serie) + 1, len(serie) + 13).reshape(-1, 1)
meses_2025 = [f'2025-{m:02d}' for m in range(1, 13)]
previsao = modelo_tend.predict(t_fut) * indices_saz

# validacao holdout: treina ate out/2024, testa nov e dez/2024
t_tr, t_te = t[:10], t[10:]
m_hold = LinearRegression().fit(t_tr, serie[:10])
saz_hold = serie[:10] / m_hold.predict(t_tr)
saz_media = np.mean(saz_hold)
pred_te = m_hold.predict(t_te) * np.array([saz_hold[8], saz_hold[9]])
mape_hold = float(np.mean(np.abs((serie[10:] - pred_te) / serie[10:])) * 100)
mae_hold = float(mean_absolute_error(serie[10:], pred_te))
rmse_hold = float(np.sqrt(mean_squared_error(serie[10:], pred_te)))

kpi['previsao_2025_total'] = round(float(previsao.sum()), 2)
kpi['previsao_2025_crescimento_pct'] = round(
    float((previsao.sum() / serie.sum() - 1) * 100), 2)
kpi['previsao_mape_holdout_pct'] = round(mape_hold, 2)
kpi['previsao_mae_holdout'] = round(mae_hold, 2)
kpi['previsao_rmse_holdout'] = round(rmse_hold, 2)

fig, ax = plt.subplots(figsize=(11, 4.8))
ax.plot(mensal.index, serie / 1e3, marker='o', color=COR_PRINCIPAL,
        label='Histórico 2024')
ax.plot(meses_2025, previsao / 1e3, marker='s', ls='--', color=COR_SECUNDARIA,
        label='Previsão 2025')
ax.axvspan(len(mensal) - 0.5, len(mensal) + 11.5, color='#f2f2f2', zorder=0)
ax.set_title('Previsão do faturamento mensal – 2025 (tendência + sazonalidade)')
ax.set_ylabel('R$ mil')
ax.tick_params(axis='x', rotation=45)
ax.legend()
salvar(fig, 'd8_previsao_2025.png')

# 7b. Modelos de regressao para prever o valor total de uma venda
feat_num = ['Quantidade', 'Preco_Unitario', 'Desconto', 'Frete']
base = pd.get_dummies(
    df[feat_num + ['Categoria_Produto', 'Forma_Pagamento', 'Valor_Total']],
    columns=['Categoria_Produto', 'Forma_Pagamento'])
X = base.drop(columns='Valor_Total')
y = base['Valor_Total']
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
modelos = {'Regressao Linear': LinearRegression(),
           'Random Forest': RandomForestRegressor(n_estimators=200,
                                                  random_state=42,
                                                  n_jobs=-1)}
res_modelos = {}
for nome, mod in modelos.items():
    mod.fit(X_tr, y_tr)
    pred = mod.predict(X_te)
    res_modelos[nome] = {
        'MAE': round(float(mean_absolute_error(y_te, pred)), 2),
        'RMSE': round(float(np.sqrt(mean_squared_error(y_te, pred))), 2),
        'R2': round(float(r2_score(y_te, pred)), 4),
    }
    print(f"   {nome}: {res_modelos[nome]}")
kpi['modelos_regressao'] = res_modelos

imp = pd.Series(modelos['Random Forest'].feature_importances_,
                index=X.columns).sort_values(ascending=False).head(8)
fig, ax = plt.subplots(figsize=(8.5, 4.2))
ax.barh(imp.index[::-1], imp.values[::-1], color=COR_PRINCIPAL)
ax.set_title('Importância das variáveis – previsão do valor da venda (Random Forest)')
salvar(fig, 'd9_importancia_variaveis.png')

# ================================================== 8. PERSISTENCIA RESULTADOS
print('8. Persistencia dos resultados')
kpis_tabela = pd.DataFrame({
    'KPI': ['Faturamento bruto', 'Receita de mercadoria', 'Total de fretes',
            'Total de descontos', 'Numero de vendas', 'Itens vendidos',
            'Ticket medio', 'Valor medio por item', 'Clientes unicos',
            'Produtos unicos', 'Devolucoes (qtd)', 'Devolucoes (valor)',
            'Taxa de devolucao (%)', 'Participacao do frete (%)',
            'Categoria lider', 'Participacao da categoria lider (%)',
            'Estado lider', 'Melhor mes', 'Faturamento do melhor mes',
            'Pior mes', 'Faturamento do pior mes',
            'Previsao de faturamento 2025', 'Crescimento previsto 2025 (%)',
            'MAPE do modelo de previsao (%)'],
    'Valor': [brl(kpi['faturamento_bruto']), brl(kpi['receita_mercadoria']),
              brl(kpi['total_frete']), brl(kpi['total_descontos']),
              kpi['num_vendas'], kpi['itens_vendidos'],
              brl(kpi['ticket_medio']), brl(kpi['valor_medio_item']),
              kpi['clientes_unicos'], kpi['produtos_unicos'],
              kpi['devolucoes_qtd'], brl(kpi['devolucoes_valor']),
              kpi['taxa_devolucao_pct'], kpi['participacao_frete_pct'],
              kpi['categoria_top'], kpi['participacao_top_categoria_pct'],
              kpi['estado_top'], kpi['melhor_mes'],
              brl(kpi['faturamento_melhor_mes']), kpi['pior_mes'],
              brl(kpi['faturamento_pior_mes']),
              brl(kpi['previsao_2025_total']),
              kpi['previsao_2025_crescimento_pct'],
              kpi['previsao_mape_holdout_pct']],
})
kpis_tabela.to_csv(os.path.join(DIR_RES, 'kpis.csv'), sep=';', index=False)
with open(os.path.join(DIR_RES, 'resultados.json'), 'w', encoding='utf-8') as f:
    json.dump({'qualidade_antes': qualidade, 'kpis': kpi,
               'por_categoria': {k: round(float(v), 2) for k, v in por_categoria.items()},
               'por_estado': {k: round(float(v), 2) for k, v in por_estado.items()},
               'por_pagamento': {k: round(float(v), 2) for k, v in por_pagamento.items()},
               'top_produtos': {k: round(float(v), 2) for k, v in top_produtos.head(10).items()},
               'faturamento_mensal': {k: float(v) for k, v in mensal.items()},
               'previsao_2025': {m: round(float(v), 2) for m, v in zip(meses_2025, previsao)},
               }, f, ensure_ascii=False, indent=2)
print('Concluido.')
