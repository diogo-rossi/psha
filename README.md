# PSHA didático – fonte areal

App em Streamlit que mostra, passo a passo, o cálculo da ameaça sísmica
probabilística (PSHA) para uma fonte areal uniforme. O resultado é a curva de
frequência anual de excedência (AFE) em função da aceleração.

## O que o app mostra

1. **Gutenberg-Richter:** número anual de eventos por intervalo de magnitude
   (`log Nc = a − b·M`).
2. **Área:** fração da área total contida em cada anel de distância em torno do
   sítio.
3. **GMPE:** aceleração mediana em função da distância, com ±σ e a distribuição
   lognormal em R. A área sombreada é P(Acc ≥ A).
4. **Ameaça:** AFE = Σ N(M) · (Área/Área total) · P(Acc ≥ A | M, R), e o tempo
   de retorno T = 1/AFE.

## GMPEs disponíveis

- **Toro et al. (1997):** regiões Midcontinent e Gulf, magnitude de momento ou
  Lg. O σ inclui as partes aleatória e epistêmica (Tabelas 3 e 4, Eqs. 5 e 6).
- **Atkinson (2015):** M 3–6, R ≤ 40 km (com o termo c4 para distâncias
  maiores). O σ total da Tabela 2 é convertido de log10 para ln.

## Como rodar

Instalar dependências

```bash
pip install -r requirements.txt
```

Rodar com streamlit

```
streamlit run psha.py
```

ou rodar diretamente

```
python psha.py
```

ou acessar on line:

https://simple-psha.streamlit.app/

## Estrutura

```
psha.py
requirements.txt
data/
├── Toro1997_Table2_{Midcontinent|Gulf}_{MomentMagnitude|LgMagnitude}.csv
├── Toro1997_sigma_{Midcontinent|Gulf}_{MomentMagnitude|LgMagnitude}.csv
└── Atkinson2015_Table2.csv
```

## Observações

- As acelerações estão em fração de g (`g = 10 m/s²` no código).
- As distâncias são os pontos médios de anéis espaçados geometricamente, e
  entram diretamente nas GMPEs.
- Uso didático: a sismicidade é uniforme na área e não há árvore lógica.

## Referências

- Toro, G. R., Abrahamson, N. A., Schneider, J. F. (1997). _Seismological
  Research Letters_, 68(1), 41–57. https://doi.org/10.1785/gssrl.68.1.41
- Atkinson, G. M. (2015). _Bulletin of the Seismological Society of America_,
  105(2A), 981–992. https://doi.org/10.1785/0120140142
