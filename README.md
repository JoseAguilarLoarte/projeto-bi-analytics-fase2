# Projeto de Business Intelligence e Analytics — Fase 2

Solução completa de BI e Analytics para um cliente do setor de **e-commerce**
(disciplina Projeto em Business Intelligence e Analytics — PUCRS Online).

## Contexto

O cliente não confiava nos relatórios de vendas produzidos pelo setor de TI.
Uma análise preliminar do arquivo `vendas.csv` (1.000 vendas de 2024) confirmou
problemas de qualidade: IDs de venda duplicados, 16 valores totais negativos
sem identificação de devolução e valor total calculado sem o frete.

## Solução

Pipeline de BI implementado em **Google Colab** (Python 3):

1. **Coleta** — leitura em lote do CSV exportado pelo sistema transacional;
2. **Perfil de qualidade** — medição de unicidade, completude e consistência;
3. **ETL** — padronização numérica e textual, classificação de devoluções,
   regra auditável de receita (`Receita_Bruta = Valor_Total + Frete`),
   tratamento de IDs duplicados e validação de regras de negócio;
4. **Data Warehouse** — esquema estrela (`fato_vendas` + 5 dimensões);
5. **KPIs** — faturamento, ticket médio, sazonalidade, devoluções etc.;
6. **Dashboards** — 9 visualizações (matplotlib/seaborn);
7. **Analytics preditivo** — previsão do faturamento mensal de 2025
   (tendência + sazonalidade) e modelos de regressão (scikit-learn);
8. **Persistência** — CSVs tratados, `kpis.csv` e `resultados.json`.

## Estrutura do repositório

```
├── dados/                 # vendas.csv (bruto) e saídas do ETL + esquema estrela
├── dashboards/            # 9 visualizações (PNG) + diagrama de arquitetura
├── notebooks/             # Fase2_BI_Analytics.ipynb (executável no Colab)
├── resultados/            # kpis.csv e resultados.json
├── src/                   # pipeline_fase2.py (versão script do notebook)
├── requirements.txt
└── README.md
```

## Como executar

**No Google Colab (recomendado):** abra `notebooks/Fase2_BI_Analytics.ipynb`
no Colab e execute *Ambiente de execução → Executar tudo*, enviando o arquivo
`vendas.csv` quando solicitado.

**Localmente:**

```bash
pip install -r requirements.txt
python src/pipeline_fase2.py
```

## Principais resultados

| Indicador | Valor |
|---|---|
| Faturamento bruto 2024 | R$ 5.902.674,31 |
| Ticket médio | R$ 5.998,65 |
| Taxa de devolução | 1,6% (16 vendas) |
| Categoria líder | Tecnologia (~67% da receita) |
| Melhor mês | junho/2024 (R$ 640,7 mil) |
| Previsão de faturamento 2025 | R$ 4,19 milhões (−29% vs 2024) |
| MAPE do modelo de previsão (holdout) | 22,68% |
| Melhor modelo de regressão | Random Forest (R² = 0,9991) |

## Documentação

- `src/pipeline_fase2.py` — pipeline comentado por etapa;
- `notebooks/Fase2_BI_Analytics.ipynb` — versão interativa com explicações em Markdown;
- Dicionário de dados na Seção 3 do relatório da Fase 2.
