# %%          BIBLIOTECAS
############# BIBLIOTECAS #########################################################################

import streamlitrunner as sr

sr.run(fill_page_content=True, screen=0, runner_magic_enabled=False)

import subprocess
import os
import shutil
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from scipy.stats import norm
from numpy import pi, sqrt, exp, log as ln, log10 as log, maximum as max
from pandas import DataFrame
from plotly.graph_objects import Figure, Scatter
from typing import Any
from pathlib import Path

DATA = Path(__file__).parent / "data"

COLUMNS = shutil.get_terminal_size().columns

print_sep = lambda: print("-" * COLUMNS)


def print_center(s: str, fillchar: str = "-"):
    print(f"  {s}  ".center(COLUMNS, fillchar))


np.set_printoptions(edgeitems=30, linewidth=100000)
pd.set_option("display.width", COLUMNS)  # largura fixa, sem depender do terminal
pd.set_option("display.max_columns", None)  # mostra todas as colunas
pd.set_option("display.max_rows", 1000)  # ajuste se precisar

# %%          FUNCOES PRINCIPAIS
############# FUNCOES PRINCIPAIS #########################################################################


def toro_et_al_1997(M, Rjb):
    """https://doi.org/10.1785/gssrl.68.1.41"""
    Rm = sqrt(Rjb**2 + C7**2)  # Eq. 4
    lnY = C1 + C2 * (M - 6) + C3 * (M - 6) ** 2 - C4 * ln(Rm) - (C5 - C4) * max(ln(Rm / 100), 0) - C6 * Rm  # Eq. 3
    return exp(lnY)


def sigma_toro(Mw, Rjb, f):
    """https://doi.org/10.1785/gssrl.68.1.41"""
    s_mag = np.interp(Mw, [f.mag_1, f.mag_2, f.mag_3], [f.sa_mag_1, f.sa_mag_2, f.sa_mag_3])  # Table 3
    s_dist = np.interp(Rjb, [5.0, 20.0], [f.sa_R5, f.sa_R20])  # Table 4
    sigma_a = sqrt(s_mag**2 + s_dist**2)  # Eq. 5
    sigma_e = f.se_a + f.se_b * (Mw - 6)  # Eq. 6
    return sqrt(sigma_a**2 + sigma_e**2)  # total (p. 52)


def atkinson2015(Mw, R_hypo):
    """https://doi.org/10.1785/0120140142"""
    h_eff = max(1, 10 ** (-1.72 + 0.43 * Mw))  # Eq. 3
    R = sqrt(R_hypo**2 + h_eff**2)  # Eq. 2
    logY = c0 + c1 * Mw + c2 * Mw**2 + c3 * log(R)  # Eq. 1
    if r.max() > 40:
        logY += c4 * R  # Eq. 4
    Y_cm_per_s2 = 10 ** (logY)
    return Y_cm_per_s2 / (100 * g)  # cm/s² para fracao de g (g em m/s²)


def GR(m):
    logNc = a - b * m
    return 10**logNc


def N(m):
    return GR(m - dM / 2) - GR(m + dM / 2)


def area_anel(Re, Ri):
    return pi * (Re**2 - Ri**2)


def number(s: str | None, integer: bool = False):
    return 0 if s is None else int(s) if integer else float(s)


# %%          FUNCOES PARA CARREGAR DADOS
############# FUNCOES PARA CARREGAR DADOS #########################################################################


@st.cache_data
def carregar_tabela(fonte: str, regiao: str | None, mag: str | None) -> DataFrame:
    # freq como texto por causa do "PGA"
    if fonte.startswith("Toro"):
        return pd.read_csv(DATA / f"Toro1997_Table2_{regiao}_{mag}.csv", dtype={"freq": str}, index_col="freq")
    if fonte.startswith("Atkinson"):
        return pd.read_csv(DATA / f"Atkinson2015_Table2.csv", dtype={"freq": str}, index_col="freq")


@st.cache_data
def carregar_sigma(regiao, mag):
    # freq como texto por causa do "PGA"
    return pd.read_csv(DATA / f"Toro1997_sigma_{regiao}_{mag}.csv", dtype={"freq": str}, index_col="freq")


# %%          FUNCOES PARA GERAR A PAGINA
############# FUNCOES PARA GERAR A PAGINA #########################################################################


def escala_toggles(widget, nome, x_log=True, y_log=True, pode_trocar_x=True, pode_trocar_y=True):
    """Desenha os toggles de escala de um gráfico e devolve (x_log, y_log)."""
    both = all([pode_trocar_x, pode_trocar_y])
    cols = widget.columns(2 if both else 1)
    if pode_trocar_x:
        x_log = cols[0].toggle(f"X {nome} em log", value=x_log)
    if pode_trocar_y:
        y_log = cols[1 if both else 0].toggle(f"Y {nome} em log", value=y_log)
    return x_log, y_log


def aplicar_escala(fig: Figure, x_log: bool, y_log: bool, x_titulo: str, y_titulo: str):
    fig.update_xaxes(title=dict(text=x_titulo, standoff=0), type="log" if x_log else "linear")
    fig.update_yaxes(title=dict(text=y_titulo, standoff=0), type="log" if y_log else "linear")

    comum: dict[str, Any] = dict(
        showline=True,
        linecolor="black",
        linewidth=1.5,
        mirror="ticks",  # borda e marcações nos 4 lados
        ticks="inside",
        ticklen=6,
        tickcolor="black",
        showgrid=True,
        gridcolor="#bebebe",
        zeroline=False,
    )
    minor = dict(showgrid=True, gridcolor="#e0e0e0", ticks="inside", ticklen=3, tickcolor="black")

    fig.update_xaxes(minor=minor, **comum)
    fig.update_yaxes(minor=minor, **comum)
    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        # font=dict(family="Arial", size=13, color="black"),
        margin=dict(l=0, r=10, t=35, b=0),
        showlegend=False,
    )
    fig.update_layout(plot_bgcolor="white")
    return fig


def add_text(fig: Figure, text: str, font_size: int = 12):
    fig.add_annotation(
        text=text,
        xref="paper",
        yref="paper",
        x=1,
        y=1,  # um pouco para dentro do canto
        xanchor="right",
        yanchor="top",  # alinha o texto pelo canto dele
        showarrow=False,
        font=dict(size=font_size, color="black"),
        bgcolor="white",  # fundo da caixa
        bordercolor="black",  # cor do contorno
        borderwidth=1,  # espessura do contorno (0 = sem contorno)
        borderpad=6,  # espaço entre o texto e a borda
    )


def figura_GR():
    return Figure(
        [
            Scatter(x=[Minf, Minf], y=[1e-6, GR(Minf)], mode="lines", line=dict(color="blue", width=1.5)),
            Scatter(x=[Mwmin, Minf], y=[GR(Minf), GR(Minf)], mode="lines", line=dict(color="blue", width=1.5)),
            Scatter(x=[Msup, Msup], y=[1e-6, GR(Msup)], mode="lines", line=dict(color="green", width=1.5)),
            Scatter(x=[Mwmin, Msup], y=[GR(Msup), GR(Msup)], mode="lines", line=dict(color="green", width=1.5)),
            Scatter(x=[M, M], y=[1e-6, GR(M)], mode="lines", line=dict(color="black", width=1.5)),
            Scatter(x=[Mwmin, M], y=[GR(M), GR(M)], mode="lines", line=dict(color="black", width=1.5)),
            Scatter(x=m, y=Nc, mode="lines", line=dict(color="red")),
        ],
    )


def figura_anel(Re, Ri, n=300):
    Rm = (Ri + Re) / 2
    t = np.linspace(0, 2 * np.pi, n)
    cos, sin = np.cos(t), np.sin(t)

    # anel preenchido: círculo externo + círculo interno no sentido inverso
    anel = Scatter(
        x=np.concatenate([Re * cos, Ri * cos[::-1]]),
        y=np.concatenate([Re * sin, Ri * sin[::-1]]),
        fill="toself",
        fillcolor="rgba(0, 0, 255, 0.2)",
        line=dict(width=0),
        hoverinfo="skip",
    )

    # contornos
    externo = Scatter(x=Re * cos, y=Re * sin, mode="lines", line=dict(color="blue", width=2))
    interno = Scatter(x=Ri * cos, y=Ri * sin, mode="lines", line=dict(color="blue", width=2))
    medio = Scatter(x=Rm * cos, y=Rm * sin, mode="lines", line=dict(color="blue", width=1, dash="dash"))

    # centro
    centro = Scatter(x=[0], y=[0], mode="markers", marker=dict(symbol="triangle-up", size=12, color="red"))

    setas = [
        (Ri, -30, f"R<sub>i</sub> = {Ri:g}"),
        (Rm, 30, f"R<sub>m</sub> = {Rm:g}"),
        (Re, 120, f"R<sub>e</sub> = {Re:g}"),
    ]
    anotacoes = []
    for r, ang, rotulo in setas:
        c, s = np.cos(np.radians(ang)), np.sin(np.radians(ang))
        anotacoes.append(
            dict(
                x=r * c,
                y=r * s,
                ax=0,
                ay=0,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                text="",
                showarrow=True,
                arrowhead=2,
                arrowsize=1.2,
                arrowwidth=1.5,
                arrowcolor="black",
            )
        )
        anotacoes.append(
            dict(
                x=0.55 * r * c,
                y=0.55 * r * s,
                xref="x",
                yref="y",
                text=rotulo,
                showarrow=False,
                font=dict(size=13, color="black"),
                bgcolor="white",
                borderpad=2,
            )
        )

        lim = 1.1 * max(Ri, Re)
        eixo = dict(
            range=[-lim, lim],
            showline=True,
            linecolor="black",
            linewidth=1.5,
            mirror="ticks",  # borda
            ticks="inside",
            ticklen=6,
            tickcolor="black",
            showgrid=True,
            gridcolor="#b0b0b0",  # grid
            minor=dict(showgrid=True, gridcolor="#e8e8e8"),
            zeroline=False,
        )

    return Figure(
        [anel, externo, medio, interno, centro],
        layout=dict(
            xaxis=dict(eixo, title="x (km)"),
            yaxis=dict(eixo, title="y (km)", scaleanchor="x", scaleratio=1),
            plot_bgcolor="white",
            paper_bgcolor="white",
            font=dict(color="black"),
            showlegend=False,
            margin=dict(l=60, r=20, t=20, b=50),
            annotations=anotacoes,
        ),
    )


def gera_gaussiana(R, med, std, minlim, maxlim, x_log=True, y_log=True, A=None, largura=0.15, nsig=3, n=200):
    """Distribuição lognormal da aceleração em R, deitada sobre o gráfico da GMPE.

    R: distância onde a curva é desenhada; med: aceleração mediana (g);
    std: desvio padrão em ln; minlim, maxlim: limites do eixo x (para a largura);
    largura: fração do eixo x ocupada pelo pico; nsig: até quantos σ desenhar.
    """

    def densidade(z):
        y = med * np.exp(z * std)
        # eixo y em log: densidade de ln(Y) -> gaussiana simétrica
        # eixo y linear: densidade de Y -> lognormal assimétrica
        d = norm.pdf(z) if y_log else norm.pdf(z) / (y * std)
        return y, d

    def posicao_x(d):
        # a largura é medida no espaço em que o eixo é desenhado
        if x_log:
            return R * 10 ** (largura * np.log10(maxlim / minlim) * d)
        return R + largura * (maxlim - minlim) * d

    z = np.linspace(-nsig, nsig, n)
    y, d = densidade(z)
    dmax = d.max()

    tracos = [Scatter(x=posicao_x(d / dmax), y=y, mode="lines", line=dict(color="purple", width=2), name="Distribuição lognormal", hoverinfo="skip")]

    # área de excedência: de A até +nsig·σ
    if A is not None:
        zA = np.log(A / med) / std
        if zA < nsig:
            zf = np.linspace(max(zA, -nsig), nsig, n // 2)
            yf, df = densidade(zf)
            xf = posicao_x(df / dmax)
            tracos.append(
                Scatter(
                    x=np.concatenate([[R], xf, [R]]),
                    y=np.concatenate([[yf[0]], yf, [yf[-1]]]),
                    fill="toself",
                    fillcolor="rgba(128, 0, 128, 0.3)",
                    line=dict(width=0),
                    name=f"P(Acc ≥ {A:g}g) = {norm.sf(zA):.3f}",
                    hoverinfo="skip",
                )
            )
    return tracos


# %%          DADOS
############# DADOS #########################################################################

g = 10  # m/s²

sec1, sec2, sec3, sec4, sec5 = st.columns([0.8, 0.8, 0.65, 0.8, 1.5])

with sec1:
    with st.container(border=True):
        st.markdown("**Fonte sísmica (Gutenberg-Richter)**")
        col1, col2, col3 = st.columns([1, 0.4, 0.4])
        Atotal = number(col1.text_input("Área total (km²)", 10e6))
        a = number(col2.text_input("a", 4.3))
        b = number(col3.text_input("b", 1.0))

with sec2:
    with st.container(border=True):
        st.markdown("**Magnitudes**")
        col1, col2, col3 = st.columns(3)
        Mwmin = number(col1.text_input("$M_{w,MIN}$", 2.5))
        Mwmax = number(col2.text_input("$M_{w,MAX}$", 6.0))
        dM = number(col3.text_input("$ΔM$", 0.50))

with sec3:
    with st.container(border=True):
        st.markdown("**Distâncias(km)**")
        col1, col2, col3 = st.columns(3)
        Rmin = number(col1.text_input("$R_{MIN}$", 1))
        Rmax = number(col2.text_input("$R_{MAX}$", 250))
        nR = number(col3.text_input("Pontos", 16), integer=True)

with sec4:
    with st.container(border=True):
        st.markdown(f"**Acelerações (fração de g = {g:.2f} m/s²)**")
        col1, col2, col3 = st.columns(3)
        AccMin = number(col1.text_input("$Acc_{MIN}$", 0.01))
        AccMax = number(col2.text_input("$Acc_{MAX}$", 0.15))
        dAcc = number(col3.text_input("$ΔAcc$", 0.01))

with sec5:
    with st.container(border=True):
        st.markdown("**GMPE**")
        col1, col2, col3, col4 = st.columns([1.05, 0.95, 0.8, 0.70])
        fonte1, fonte2 = "Toro (1997)", "Atkinson (2015)"
        fonte = col1.selectbox("Fonte", [fonte1, fonte2])
        regiao = col2.selectbox("Região", ["Midcontinent", "Gulf"]) if fonte == fonte1 else None
        mag = col3.selectbox("Magnitude", ["MomentMagnitude", "LgMagnitude"], format_func=lambda x: "Moment" if x == "MomentMagnitude" else "Lg") if fonte == fonte1 else None
        tabela: DataFrame = carregar_tabela(fonte, regiao, mag)
        opcoes = list(tabela.index.drop("PGV", errors="ignore"))
        freq = col4.selectbox("Frequência", opcoes, index=opcoes.index("PGA"), format_func=lambda f: f if f == "PGA" else f"{float(f):0000.1f} Hz")

        if fonte == fonte1:
            C1, C2, C3, C4, C5, C6, C7 = tabela.loc[freq][["C1", "C2", "C3", "C4", "C5", "C6", "C7"]]
            sigma = sigma_toro
            f = carregar_sigma(regiao, mag).loc[freq]
            # sigma = lambda Mw, Rjb, f: np.full_like(Mw, 0.76, dtype=float)
        else:
            c0, c1, c2, c3, c4, sigma_total = tabela.loc[freq][["c0", "c1", "c2", "c3", "c4", "sigma_total"]]
            sigma = lambda Mw, Rjb, f: np.full_like(Mw, sigma_total * ln(10), dtype=float)  # nesta fonte, o sigma esta em log10: precisa converter para ln
            f = None


# %%          CALCULOS
############# CALCULOS #########################################################################


m = np.arange(Mwmin, Mwmax + dM, dM)
r = np.geomspace(max(Rmin, 0.1), Rmax, num=int(nR))
# r = np.array([0, 2, 3, 5, 8, 12, 20, 30, 50, 70, 100, 150.0])
acc = np.arange(AccMin, AccMax + dAcc, dAcc)
gmpe = toro_et_al_1997 if fonte == fonte1 else atkinson2015

Nc = GR(m)
"""Numero de eventos acumulados `>= m` para o grafico de GR"""

mi = m[:-1] + dM / 2
"""Magnitudes nos meios dos intervalos de magnitudes"""

rint = r[:-1]
"""Raios internos dos intervalos de distancias"""

rext = r[1:]
"""Raios externos dos intervalos de distancias"""

ri = (rint + rext) / 2
"""Distancias nos meios dos intervalos de distancias"""

# ri = np.sqrt(ri ** 2 + 3**2)

ris, mis, accs = np.meshgrid(ri, mi, acc)
"""Distancias `r[i,j,k]`, magnitudes `m[i,j,k]`, aceleracoes `pga[i,j,k]`
repetidas em todas as linhas `i`, para cada distancia `j`, para cada aceleracao `k`"""

rints = np.broadcast_to(rint[None, :, None], ris.shape)
rexts = np.broadcast_to(rext[None, :, None], ris.shape)

# ---

Ns = N(mis)
"""Numero total anual de eventos em cada intervalo de magnitude `m[i,j,k] +- dM`
repetidos em todas as colunas `j`, e aceleracoes `k`, para cada magnitude `i`"""

areas = area_anel(rexts, rints)
"""Areas em cada intervalo de distancia `r[i,j,k] +- dR`
repetidas em todas as linhas `i`, e aceleracoes `k`, para cada distancia `j`"""

lambdas = Ns * areas / Atotal
"""Numero anual de eventos em cada intervalo de magnitude `m[i,j,k] +- dM`
em cada area de cada intervalo de distancia `r[i,j,k] +- dR`
como fracao da area total, repetidos para todas aceleracoes`k`"""

# ---

GMPEs = gmpe(mis, ris)
"""Medias das aceleracoes, para cada magnitude `i`, `m[i,j]`, para cada distancia `k`, `r[i,j]`"""

sigmas = sigma(mis, ris, f)
"""Desvio padrao para cada magnitude e cada raio, na frequencia/aceleracao escolhida"""

epsilons = (ln(accs) - ln(GMPEs)) / sigmas
"""Numero de desvios padrao normalizados para cada magnitude e cada raio e cada aceleracao"""

Pexcedence = norm.sf(epsilons)
"""P(acc > epsilon) para cada magnitude e cada raio e cada aceleracao"""

AFEs = lambdas * Pexcedence
"""Frequencia anual de excedencia, para cada magnitude `i`, cada raio `j`, cada aceleracao `k`"""

# %%          FIGURAS
############# FIGURAS #########################################################################

col1, col2, col3, col4, col5 = st.columns([1, 1, 1, 0.4, 1])
M = number(col1.selectbox("Magnitude - M", list(mi), index=len(mi) // 2, format_func=lambda x: f"{x:0.2f} - [{x-dM/2:0.2f} - {x+dM/2:0.2f}]"))
R = number(col2.selectbox("Distância - R (km)", list(ri), index=len(ri) // 2, format_func=lambda x: f"{x:0.2f} - [{rint[list(ri).index(x)]:0.4f} - {rext[list(ri).index(x)]:0.4f}]"))
A = col3.selectbox("Aceleração - A (g)", list(acc), index=len(acc) // 2, format_func=lambda x: f"{x:0.2f}")

idxM = list(mi).index(M)
idxR = list(ri).index(R)
idxA = list(acc).index(A)

x_log_gr, y_log_gr = escala_toggles(col4, "GR", x_log=False, y_log=True, pode_trocar_x=False)
x_log_psha, y_log_psha = escala_toggles(col5, "GMPE/AFE", x_log=True, y_log=True, pode_trocar_x=True)

col1, col2 = st.columns(2)
with col1:

    Ncmin, Ncmax = Nc.min(), Nc.max()
    if y_log_gr:
        Ncmin, Ncmax = log(Ncmin), log(Ncmax)
    Minf = M - dM / 2
    Msup = M + dM / 2
    fig1 = figura_GR()
    fig1.update_xaxes(range=[Mwmin, Mwmax])
    fig1.update_yaxes(range=[Ncmin, Ncmax])
    texto1 = (
        f"log(Nc) = {a:0.1f} - {b:0.1f} m<br>"
        f"m ≥ {Minf:g} → Nc = {GR(Minf):0.4g} eventos / ano<br>"
        f"m ≥ {Msup:g} → Nc = {GR(Msup):0.4g} eventos / ano<br>"
        f"m = {M:g} ± {dM/2} → N = {N(M):0.4g} eventos / ano<br>"
    )
    add_text(fig1, texto1)
    fig1.update_layout(title=dict(text="Gutenberg-Richter", x=0.5, xanchor="center"), height=350)
    st.plotly_chart(aplicar_escala(fig1, x_log_gr, y_log_gr, "Magnitude", "N acumulado (eventos/ano)"), width="stretch")
    # ---
    Re, Ri = rext[idxR], rint[idxR]
    Area = area_anel(Re, Ri)
    fig2 = figura_anel(Re, Ri)
    texto2 = (
        f"Área = {Area:g} km²<br>"
        f"Área / Área total = {Area / Atotal:g}<br><br>"
        f"Eventos / ano em:<br>{Ri:.2f} km ≤ R ≤ {Re:.2f} km:<br>Rmed = {R:.2f} km<br>"
        f"<br> Ne = N × Área / Área total<br>Ne = {N(M) * Area / Atotal:g} eventos / ano<br>"
    )
    fig2.update_layout(title=dict(text="Área", x=0.5, xanchor="center"))
    add_text(fig2, texto2)
    st.plotly_chart(aplicar_escala(fig2, False, False, "Distância (km)", "Distância (km)"), width="stretch")

with col2:

    curvas = []
    GMPEo = GMPEs[:, :, 0]
    sigmas0 = sigmas[:, :, 0]
    # cor fixa por posição relativa à magnitude escolhida
    cores_vizinhas = {-4: "gray", -3: "navy", -2: "cyan", -1: "blue", +1: "orange", +2: "red", +3: "darkred", +4: "magenta"}
    for offset, cor in cores_vizinhas.items():
        i = idxM + offset
        if 0 <= i < len(mi):
            curvas.append(Scatter(x=ri, y=GMPEo[i], mode="lines", line=dict(color=cor, width=1.5), name=f"M = {mi[i]:.2f}"))

    # magnitude escolhida: sempre verde e mais grossa, igual às linhas de ±σ
    cor_M = "green"
    curvas.append(Scatter(x=ri, y=GMPEo[idxM], mode="lines", line=dict(color=cor_M, width=3), name=f"M = {M:.2f}"))
    curvas.append(Scatter(x=ri, y=GMPEo[idxM] * exp(sigmas0[idxM]), mode="lines", line=dict(color=cor_M, dash="dash"), name=f"M = {M:.2f} + σ"))
    curvas.append(Scatter(x=ri, y=GMPEo[idxM] * exp(-sigmas0[idxM]), mode="lines", line=dict(color=cor_M, dash="dash"), name=f"M = {M:.2f} − σ"))

    rimin, rimax = ri.min(), ri.max()
    med, s = GMPEo[idxM, idxR], sigmas0[idxM, idxR]
    AccPlotMin = np.min([GMPEo.min(), med * exp(-3 * s), A])
    AccPlotMax = np.max([GMPEo.max(), med * exp(3 * s), A])

    curvas.append(Scatter(x=[rimin, rimax], y=[A, A], mode="lines", line=dict(color="black", width=1, dash="dash"), name=f"Acc. = {A:g}g"))
    curvas.append(Scatter(x=[R, R], y=[AccPlotMin, AccPlotMax], mode="lines", line=dict(color="black", width=2.0), showlegend=False))
    curvas.append(Scatter(x=[rimin, R], y=[GMPEo[idxM, idxR], GMPEo[idxM, idxR]], mode="lines", line=dict(color="black", width=2.0), showlegend=False))
    curvas.extend(gera_gaussiana(R, GMPEo[idxM, idxR], sigmas0[idxM, idxR], rimin, rimax, x_log=x_log_psha, y_log=y_log_psha, A=A))

    fig3 = Figure(curvas)
    fig3 = aplicar_escala(fig3, x_log_psha, y_log_psha, "Distância (km)", "Aceleracao (g)")
    fig3.update_layout(title=dict(text="GMPE", x=0.5, xanchor="center"), height=350, showlegend=True, margin=dict(l=00, r=0, t=30, b=0))

    if y_log_psha:
        AccPlotMin, AccPlotMax = log(AccPlotMin), log(AccPlotMax)
    fig3.update_yaxes(range=[AccPlotMin, AccPlotMax])
    texto3 = (
        f"Para:<br> M = {M:.2f}<br>R = {R:g} km<br>Acc. Med = {GMPEo[idxM, idxR]:.4f}g<br><br>"
        f"P(Acc ≥ {A:g}g) = {Pexcedence[idxM, idxR, idxA]:f}<br><br>"
        f"Taxa anual de ocorrencias:<br>"
        f"λ = Ne × P = {AFEs[idxM, idxR, idxA]:g}<br>"
    )
    add_text(fig3, texto3)
    st.plotly_chart(fig3, width="stretch")
    # ---
    afe = []
    for i in range(len(acc)):
        afe.append(AFEs[:, :, i].sum())
    afe = np.array(afe)
    afeA = AFEs[:, :, idxA].sum()
    fig4 = Figure(
        [
            Scatter(x=acc, y=afe, mode="lines+markers"),
            Scatter(x=[A, A], y=[afe.min(), afeA], mode="lines", line=dict(color="black", width=1.5)),
            Scatter(x=[acc.min(), A], y=[afeA, afeA], mode="lines", line=dict(color="black", width=1.5)),
        ]
    )
    texto4 = f"Para aceleracao = {A:.2f}g<br><br>" f"Taxa anual de ocorrencias:<br>AFE = Σλ = {afeA:g}<br>eventos / ano<br><br>" f"Tempo de retorno:<br>T = {1/afeA:g} anos"
    Accmin, Accmax = acc.min(), acc.max()
    if x_log_psha:
        Accmin, Accmax = log(Accmin), log(Accmax)
    Afemin, Afemax = afe.min(), afe.max()
    if y_log_psha:
        Afemin, Afemax = log(Afemin), log(Afemax)
    fig4.update_layout(title=dict(text="Ameaça", x=0.5, xanchor="center"))
    fig4.update_xaxes(range=[Accmin, Accmax])
    fig4.update_yaxes(range=[Afemin, Afemax])
    add_text(fig4, texto4)
    fig4 = aplicar_escala(fig4, x_log_psha, y_log_psha, "Aceleracao (g)", "Taxa anual de ocorrencia (Σλ) - AFE")
    st.plotly_chart(fig4, width="stretch")


# %%          PRINTS
############# PRINTS #########################################################################
df_GR = DataFrame(Ns[:, :, idxA], index=mi).iloc[:, 0]
df_lambdas = DataFrame(lambdas[:, :, idxA], index=mi, columns=ri)
df_Ns = DataFrame(Ns[:, :, idxA], index=mi, columns=ri)
df_ris = DataFrame(ris[:, :, idxA], index=mi, columns=ri)
df_mis = DataFrame(mis[:, :, idxA], index=mi, columns=ri)
df_areas = DataFrame(areas[:, :, idxA], index=mi, columns=ri)
df_GMPEs = DataFrame(GMPEs[:, :, idxA], index=mi, columns=ri)
df_sigmas = DataFrame(sigmas[:, :, idxA], index=mi, columns=ri)
df_epsilons = DataFrame(epsilons[:, :, idxA], index=mi, columns=ri)
df_Pexceed = DataFrame(Pexcedence[:, :, idxA], index=mi, columns=ri)
df_AFEs = DataFrame(AFEs[:, :, idxA], index=mi, columns=ri)

subprocess.run("cls" if os.name == "nt" else "clear", shell=True)


print_center(f"Resultados para Aceleracao = {A}g", fillchar="=")
print()

print("GMPE utilizada:", fonte)
if fonte == fonte1:
    print("C1 =", C1)
    print("C2 =", C2)
    print("C3 =", C3)
    print("C4 =", C4)
    print("C5 =", C5)
    print("C6 =", C6)
    print("C7 =", C7)
    print("sigma varia com M, R")
else:
    print("c0 =", c0)
    print("c1 =", c1)
    print("c2 =", c2)
    print("c3 =", c3)
    print("c4 =", c4)
    print("sigma =", sigma_total * ln(10))
print()

print_center("Numero anual total de eventos para cada magnitude 'i'")
print()
print("M ± ΔM | Eventos/ano")
print(df_GR)
print()
print_center("Numero anual de eventos para cada magnitude 'i' e distancia 'j'")
print()
print("Unidade: eventos/ano")
print()
print(df_lambdas)
print()
print_sep()
print_center("Valores da GMPE (mediana da aceleracao) para cada magnitude 'i' e distancia 'j'")
print()
print(f"Unidade: fracao de 'g={g:g} m/s²'")
print()
print(df_GMPEs)
print()
print_center("Desvios padrao da GMPE em ln(aceleracao) para cada magnitude 'i' e distancia 'j'")
print()
print(df_sigmas)
print()
print_center("Numero de desvios padrao normalizados da GMPE para cada magnitude 'i' e distancia 'j'")
print()
print(df_epsilons)
print()
print_center(f"Probabilidade de excedencia 'P(aceleracao ≥ {A:g}g)' para cada magnitude 'i' e distancia 'j'")
print()
print(df_Pexceed)
print()
print_sep()
print_center(f"Frequencias anuais de excedencia de aceleracao ≥ {A:g}g, para cada magnitude 'i' e distancia 'j'")
print()
print("Unidade: eventos/ano")
print()
df_AFEs['Total'] = df_AFEs.sum(axis=1, numeric_only=True)
print(df_AFEs)
print()
print("AFE =", AFEs[:, :, idxA].sum(), "eventos / ano")
print()
print("Tempo de retorno =", 1/AFEs[:, :, idxA].sum(), "anos")
print()
print_sep()
