"""Testes sintéticos para as funções de visualização e verificação de dados."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from greenaccess_jp import config, plots


def _tabela_recortes_sintetica() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "recorte": [
                "60+ anos",
                "0–14 anos",
                "FCU",
                "Demais setores urbanos",
            ],
            "n_setores": [85, 90, 20, 80],
            "pop_base": [100, 200, 200, 800],
            "pop_acima_400": [40, 100, 104, 356],
            "pct_acima_400": [40.0, 50.0, 52.0, 44.5],
            "pop_acima_800": [12, 50, 30, 150],
            "pct_acima_800": [12.0, 25.0, 15.0, 18.75],
        }
    )


def test_slopegraph_grupos_limiares_valores_e_inversao() -> None:
    df = _tabela_recortes_sintetica()
    fig, titulo = plots.plotar_slopegraph_grupos_limiares(df)
    try:
        ax = fig.axes[0]
        plots.verificar_dados_slopegraph_grupos_limiares(ax, df)
        assert [int(t) for t in ax.get_yticks()] == [0, 10, 20, 30, 40, 50, 60]
        assert [[float(v) for v in ln.get_ydata()] for ln in ax.lines] == [
            [50.0, 25.0],
            [40.0, 12.0],
            [52.0, 15.0],
            [44.5, 18.75],
        ]
        assert titulo == (
            "Nas Favelas e Comunidades Urbanas, mais gente vive acima de 400 m "
            "(52,0% contra 44,5% nos demais setores urbanos), "
            "mas menos acima de 800 m (15,0% contra 18,8%)"
        )
    finally:
        plt.close(fig)


def test_slopegraph_grupos_rejeita_dados_sem_inversao() -> None:
    df = _tabela_recortes_sintetica()
    df.loc[df["recorte"] == "FCU", "pop_acima_800"] = 40
    df.loc[df["recorte"] == "FCU", "pct_acima_800"] = 20.0
    with pytest.raises(AssertionError):
        plots.plotar_slopegraph_grupos_limiares(df)


def test_slopegraph_grupos_rejeita_ponto_ou_rotulo_errado() -> None:
    df = _tabela_recortes_sintetica()
    fig1, _ = plots.plotar_slopegraph_grupos_limiares(df)
    try:
        ax1 = fig1.axes[0]
        ax1.lines[0].set_ydata([31.0, 18.0])
        with pytest.raises(AssertionError):
            plots.verificar_dados_slopegraph_grupos_limiares(ax1, df)
    finally:
        plt.close(fig1)

    fig2, _ = plots.plotar_slopegraph_grupos_limiares(df)
    try:
        ax2 = fig2.axes[0]
        rotulo_alvo = next(t for t in ax2.texts if "52,0%" in t.get_text())
        rotulo_alvo.set_text("Favelas e Comunidades Urbanas 53,0%")
        with pytest.raises(AssertionError):
            plots.verificar_dados_slopegraph_grupos_limiares(ax2, df)
    finally:
        plt.close(fig2)


def test_slopegraph_grupos_rotulos_proximos_sem_sobreposicao_e_em_ordem() -> None:
    df = pd.DataFrame(
        {
            "recorte": [
                "60+ anos",
                "0–14 anos",
                "FCU",
                "Demais setores urbanos",
            ],
            "n_setores": [85, 90, 20, 80],
            "pop_base": [100, 1000, 200, 1000],
            "pop_acima_400": [38, 461, 108, 460],
            "pct_acima_400": [38.0, 46.1, 54.0, 46.0],
            "pop_acima_800": [11, 186, 30, 187],
            "pct_acima_800": [11.0, 18.6, 15.0, 18.7],
        }
    )
    fig, _ = plots.plotar_slopegraph_grupos_limiares(df)
    try:
        ax = fig.axes[0]
        plots.verificar_dados_slopegraph_grupos_limiares(ax, df)
        plots.verificar_texto_figura(fig)

        txt_014_400 = next(t for t in ax.texts if t.get_text() == "0–14 anos 46,1%")
        txt_dem_400 = next(t for t in ax.texts if t.get_text() == "Demais setores urbanos 46,0%")
        assert float(txt_014_400.get_position()[1]) > float(txt_dem_400.get_position()[1])

        txt_014_800 = next(t for t in ax.texts if t.get_text() == "0–14 anos 18,6%")
        txt_dem_800 = next(t for t in ax.texts if t.get_text() == "Demais setores urbanos 18,7%")
        assert float(txt_dem_800.get_position()[1]) > float(txt_014_800.get_position()[1])
    finally:
        plt.close(fig)


def test_slopegraph_grupos_distancia_minima_entre_rotulos_proximos() -> None:
    df = pd.DataFrame(
        {
            "recorte": [
                "60+ anos",
                "0–14 anos",
                "FCU",
                "Demais setores urbanos",
            ],
            "n_setores": [85, 90, 20, 80],
            "pop_base": [100, 1000, 200, 1000],
            "pop_acima_400": [38, 462, 108, 460],
            "pct_acima_400": [38.0, 46.2, 54.0, 46.0],
            "pop_acima_800": [11, 184, 28, 186],
            "pct_acima_800": [11.0, 18.4, 14.0, 18.6],
        }
    )
    fig, _ = plots.plotar_slopegraph_grupos_limiares(df)
    try:
        ax = fig.axes[0]
        plots.verificar_dados_slopegraph_grupos_limiares(ax, df)

        txt_dem_400 = next(t for t in ax.texts if t.get_text() == "Demais setores urbanos 46,0%")
        txt_014_400 = next(t for t in ax.texts if t.get_text() == "0–14 anos 46,2%")
        y_dem_400 = float(txt_dem_400.get_position()[1])
        y_014_400 = float(txt_014_400.get_position()[1])
        assert [y_dem_400, y_014_400] == pytest.approx([44.6, 47.6])
        assert y_014_400 - y_dem_400 == pytest.approx(3.0)

        txt_014_800 = next(t for t in ax.texts if t.get_text() == "0–14 anos 18,4%")
        txt_dem_800 = next(t for t in ax.texts if t.get_text() == "Demais setores urbanos 18,6%")
        y_014_800 = float(txt_014_800.get_position()[1])
        y_dem_800 = float(txt_dem_800.get_position()[1])
        assert [y_014_800, y_dem_800] == pytest.approx([17.0, 20.0])
        assert y_dem_800 - y_014_800 == pytest.approx(3.0)
    finally:
        plt.close(fig)


def _tabela_bairros_sintetica() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "NM_BAIRRO": [
                "Bairro C",
                "Bairro Zero Um",
                "Bairro A",
                "Bairro L",
                "Bairro B",
                "Bairro E",
                "Bairro D",
                "Bairro G",
                "Bairro F",
                "Bairro I",
                "Bairro H",
                "Bairro K",
                "Bairro J",
                "Bairro Zero Dois",
            ],
            "n_setores": [5, 3, 8, 2, 6, 4, 4, 3, 3, 2, 2, 2, 2, 4],
            "pop_base": [500, 500, 800, 80, 600, 360, 400, 260, 300, 200, 220, 120, 160, 300],
            "pop_acima_400": [300, 100, 500, 50, 400, 200, 250, 150, 180, 120, 140, 80, 100, 0],
            "pct_acima_400": [
                60.0,
                20.0,
                62.5,
                62.5,
                66.66666666666667,
                55.55555555555556,
                62.5,
                57.69230769230769,
                60.0,
                60.0,
                63.63636363636363,
                66.66666666666667,
                62.5,
                0.0,
            ],
            "pop_acima_800": [250, 0, 400, 40, 300, 180, 200, 130, 150, 100, 110, 60, 80, 0],
            "pct_acima_800": [
                50.0,
                0.0,
                50.0,
                50.0,
                50.0,
                50.0,
                50.0,
                50.0,
                50.0,
                50.0,
                50.0,
                50.0,
                50.0,
                0.0,
            ],
        }
    )


def test_ranking_bairros_acima_800_ordem_cores_titulo_e_nota() -> None:
    df = _tabela_bairros_sintetica()
    fig, titulo = plots.plotar_ranking_bairros_acima_800(df, pop_acima_800_total=2000)
    try:
        ax = fig.axes[0]
        plots.verificar_dados_ranking_bairros_acima_800(ax, df, pop_acima_800_total=2000)

        nomes_desenhados = [t.get_text() for t in ax.get_yticklabels()]
        assert "Bairro Zero Um" not in nomes_desenhados
        assert "Bairro Zero Dois" not in nomes_desenhados
        assert nomes_desenhados == [
            "Bairro A",
            "Bairro B",
            "Bairro C",
            "Bairro D",
            "Bairro E",
            "Bairro F",
            "Bairro G",
            "Bairro H",
            "Bairro I",
            "Bairro J",
            "Bairro K",
            "Bairro L",
        ]

        larguras = [int(round(float(b.get_width()))) for b in ax.patches]
        assert larguras == [400, 300, 250, 200, 180, 150, 130, 110, 100, 80, 60, 40]

        cores = [mcolors.to_hex(b.get_facecolor()).upper() for b in ax.patches]
        assert cores[:10] == [config.COR_BARRA_LIMIAR.upper()] * 10
        assert cores[10:] == ["#9E9E9E", "#9E9E9E"]

        assert titulo == (
            "10 bairros reúnem 95,0% das pessoas que vivem acima de 800 m "
            "de uma praça ou parque mapeado no OpenStreetMap"
        )
        textos_fig = [" ".join(t.get_text().splitlines()) for t in fig.texts]
        assert (
            "Os outros 2 bairros não têm nenhuma pessoa acima de 800 m e não aparecem. "
            "As barras somam o total de pessoas acima de 800 m."
        ) in textos_fig
    finally:
        plt.close(fig)


def test_ranking_bairros_acima_800_rejeita_barra_ou_rotulo_errado() -> None:
    df = _tabela_bairros_sintetica()
    fig1, _ = plots.plotar_ranking_bairros_acima_800(df, pop_acima_800_total=2000)
    try:
        ax1 = fig1.axes[0]
        ax1.patches[0].set_width(390.0)
        with pytest.raises(ValueError):
            plots.verificar_dados_ranking_bairros_acima_800(ax1, df, pop_acima_800_total=2000)
    finally:
        plt.close(fig1)

    fig2, _ = plots.plotar_ranking_bairros_acima_800(df, pop_acima_800_total=2000)
    try:
        ax2 = fig2.axes[0]
        alvo = next(t for t in ax2.texts if t.get_text() == "400")
        alvo.set_text("401")
        with pytest.raises(ValueError):
            plots.verificar_dados_ranking_bairros_acima_800(ax2, df, pop_acima_800_total=2000)
    finally:
        plt.close(fig2)


def test_ranking_bairros_acima_800_trinta_linhas_sem_sobreposicao() -> None:
    nomes = [f"Bairro Sintético {i:02d}" for i in range(1, 36)]
    nomes[27] = "Jardim Cidade Universitária"
    pops_800 = [20216 - i * 650 for i in range(30)] + [0] * 5
    pops_base = [p * 2 if p > 0 else 1000 for p in pops_800]
    pcts_800 = [50.0 if p > 0 else 0.0 for p in pops_800]
    df = pd.DataFrame(
        {
            "NM_BAIRRO": nomes,
            "n_setores": [10] * 35,
            "pop_base": pops_base,
            "pop_acima_400": pops_800,
            "pct_acima_400": pcts_800,
            "pop_acima_800": pops_800,
            "pct_acima_800": pcts_800,
        }
    )
    fig, _ = plots.plotar_ranking_bairros_acima_800(df, pop_acima_800_total=sum(pops_800))
    try:
        ax = fig.axes[0]
        assert len(ax.patches) == 30
        plots.verificar_dados_ranking_bairros_acima_800(ax, df, pop_acima_800_total=sum(pops_800))
        plots.verificar_texto_figura(fig)
    finally:
        plt.close(fig)


def test_formatar_percentual_bairro() -> None:
    assert plots.formatar_percentual_bairro(0.02) == "<0,1%"
    assert plots.formatar_percentual_bairro(0.0) == "0,0%"
    assert plots.formatar_percentual_bairro(0.06) == "0,1%"
    assert plots.formatar_percentual_bairro(87.53) == "87,5%"


def _tabelas_renda_sinteticas() -> tuple[pd.DataFrame, pd.DataFrame]:
    df_quintis = pd.DataFrame(
        {
            "quintil_renda": [1, 2, 3, 4, 5],
            "n_setores": [300, 300, 300, 300, 300],
            "pop_base": [100000, 100000, 100000, 100000, 100000],
            "pct_pop_base": [20.0, 20.0, 20.0, 20.0, 20.0],
            "renda_min": [600.0, 1201.0, 1801.0, 2501.0, 5001.0],
            "renda_max": [1200.0, 1800.0, 2500.0, 5000.0, 25000.0],
            "pop_acima_400": [55000, 58000, 50000, 38000, 28000],
            "pct_acima_400": [55.0, 58.0, 50.0, 38.0, 28.0],
            "pop_acima_800": [24500, 28000, 17000, 8200, 7500],
            "pct_acima_800": [24.5, 28.0, 17.0, 8.2, 7.5],
        }
    )
    df_cobertura = pd.DataFrame(
        {
            "parte": ["Base de renda", "Sigilo de renda", "Sem moradores"],
            "n_setores": [1500, 30, 20],
            "pop_total": [500000, 3000, 0],
            "pct_setores": [96.77, 1.94, 1.29],
            "pct_pop": [99.40, 0.60, 0.0],
        }
    )
    return df_quintis, df_cobertura


def test_halteres_quintis_renda_titulo_formata_valores_com_virgula() -> None:
    df_quintis, df_cobertura = _tabelas_renda_sinteticas()
    fig, titulo = plots.plotar_halteres_quintis_renda_5_0(df_quintis, df_cobertura)
    try:
        assert titulo == (
            "Nos dois quintis de menor renda, 24,5% e 28,0% das pessoas vivem "
            "acima de 800 m de uma praça ou parque mapeado no OpenStreetMap; "
            "nos dois de maior renda, 8,2% e 7,5%"
        )
    finally:
        plt.close(fig)


def test_halteres_quintis_renda_titulo_rejeita_quando_menor_renda_nao_supera() -> None:
    df_quintis, df_cobertura = _tabelas_renda_sinteticas()
    df_quintis.loc[df_quintis["quintil_renda"] == 1, "pct_acima_800"] = 12.0
    df_quintis.loc[df_quintis["quintil_renda"] == 5, "pct_acima_800"] = 12.0
    with pytest.raises(ValueError):
        plots.montar_titulo_halteres_quintis_renda(df_quintis)
    with pytest.raises(ValueError):
        plots.plotar_halteres_quintis_renda_5_0(df_quintis, df_cobertura)


def test_halteres_quintis_renda_verificacao_rejeita_ponto_adulterado() -> None:
    df_quintis, df_cobertura = _tabelas_renda_sinteticas()
    fig, _ = plots.plotar_halteres_quintis_renda_5_0(df_quintis, df_cobertura)
    try:
        ax = fig.axes[0]
        ax.lines[1].set_xdata([20.0])
        with pytest.raises(ValueError):
            plots.verificar_dados_halteres_quintis_renda_5_0(ax, df_quintis)
    finally:
        plt.close(fig)


def _tabelas_fcu_renda_sinteticas() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df_quintis, df_cobertura = _tabelas_renda_sinteticas()
    df_fcu_quintis = pd.DataFrame(
        {
            "quintil_renda": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            "recorte": [
                "FCU",
                "Demais setores urbanos",
                "FCU",
                "Demais setores urbanos",
                "FCU",
                "Demais setores urbanos",
                "FCU",
                "Demais setores urbanos",
                "FCU",
                "Demais setores urbanos",
            ],
            "n_setores": [180, 120, 60, 240, 10, 290, 5, 295, 1, 299],
            "pop_base": [
                50000,
                50000,
                20000,
                80000,
                1000,
                99000,
                500,
                99500,
                20,
                99980,
            ],
            "pop_acima_400": [26000, 29000, 10000, 48000, 450, 49550, 170, 37830, 0, 28000],
            "pct_acima_400": [52.0, 58.0, 50.0, 60.0, 45.0, 50.05, 34.0, 38.02, 0.0, 28.01],
            "pop_acima_800": [7650, 16850, 2220, 25780, 206, 16794, 115, 8085, 0, 7500],
            "pct_acima_800": [15.3, 33.7, 11.1, 32.2, 20.6, 17.0, 23.0, 8.1, 0.0, 7.5],
        }
    )
    return df_fcu_quintis, df_quintis, df_cobertura


def test_barras_fcu_quintis_renda_titulo_formata_valores_com_virgula() -> None:
    df_fcu, df_quintis, df_cobertura = _tabelas_fcu_renda_sinteticas()
    fig, titulo = plots.plotar_barras_fcu_quintis_renda_5_0(
        df_fcu, df_quintis, df_cobertura
    )
    try:
        assert titulo == (
            "Nos dois quintis de menor renda, o percentual acima de 800 m é menor "
            "nas Favelas e Comunidades Urbanas (15,3% e 11,1%) do que nos demais "
            "setores urbanos (33,7% e 32,2%)"
        )
    finally:
        plt.close(fig)


def test_barras_fcu_quintis_renda_titulo_rejeita_quando_fcu_nao_menor() -> None:
    df_fcu, df_quintis, df_cobertura = _tabelas_fcu_renda_sinteticas()
    df_fcu_q1 = df_fcu.copy()
    df_fcu_q1.loc[
        (df_fcu_q1["quintil_renda"] == 1) & (df_fcu_q1["recorte"] == "FCU"),
        "pct_acima_800",
    ] = 33.7
    with pytest.raises(ValueError):
        plots.montar_titulo_fcu_quintis_renda(df_fcu_q1)
    with pytest.raises(ValueError):
        plots.plotar_barras_fcu_quintis_renda_5_0(df_fcu_q1, df_quintis, df_cobertura)

    df_fcu_q2 = df_fcu.copy()
    df_fcu_q2.loc[
        (df_fcu_q2["quintil_renda"] == 2) & (df_fcu_q2["recorte"] == "FCU"),
        "pct_acima_800",
    ] = 35.0
    with pytest.raises(ValueError):
        plots.montar_titulo_fcu_quintis_renda(df_fcu_q2)


def test_barras_fcu_quintis_renda_lista_base_pequena_por_extenso_e_vazia() -> None:
    df_fcu, df_quintis, _ = _tabelas_fcu_renda_sinteticas()
    assert (
        plots.listar_quintis_base_pequena_fcu(df_fcu, df_quintis)
        == "O 3º, o 4º e o 5º quintil"
    )
    df_fcu_grande = df_fcu.copy()
    df_fcu_grande.loc[df_fcu_grande["recorte"] == "FCU", "pop_base"] = 10000
    df_fcu_grande.loc[
        df_fcu_grande["recorte"] == "Demais setores urbanos", "pop_base"
    ] = 90000
    assert plots.listar_quintis_base_pequena_fcu(df_fcu_grande, df_quintis) == ""


def test_barras_fcu_quintis_renda_verificacao_rejeita_barra_adulterada() -> None:
    df_fcu, df_quintis, df_cobertura = _tabelas_fcu_renda_sinteticas()
    fig, _ = plots.plotar_barras_fcu_quintis_renda_5_0(
        df_fcu, df_quintis, df_cobertura
    )
    try:
        ax = fig.axes[0]
        ax.patches[0].set_width(25.0)
        with pytest.raises(ValueError):
            plots.verificar_dados_fcu_quintis_renda_5_0(ax, df_fcu, df_quintis)
    finally:
        plt.close(fig)


def test_barras_fcu_quintis_renda_todas_preenchidas() -> None:
    df_fcu, df_quintis, df_cobertura = _tabelas_fcu_renda_sinteticas()
    fig, _ = plots.plotar_barras_fcu_quintis_renda_5_0(
        df_fcu, df_quintis, df_cobertura
    )
    try:
        ax = fig.axes[0]
        assert len(ax.patches) == 10
        for idx_fcu in (0, 2, 4, 6, 8):
            p = ax.patches[idx_fcu]
            assert p.get_facecolor()[3] == pytest.approx(1.0)
            assert (
                mcolors.to_hex(p.get_facecolor()).upper()
                == config.COR_BARRA_LIMIAR.upper()
            )
            assert p.get_edgecolor()[3] == pytest.approx(0.0)
        for idx_dem in (1, 3, 5, 7, 9):
            p = ax.patches[idx_dem]
            assert p.get_facecolor()[3] == pytest.approx(1.0)
            assert (
                mcolors.to_hex(p.get_facecolor()).upper()
                == config.COR_DEMAIS_SETORES_URBANOS.upper()
            )
            assert p.get_edgecolor()[3] == pytest.approx(0.0)
    finally:
        plt.close(fig)


def test_barras_fcu_quintis_renda_cores_textos_grupos() -> None:
    df_fcu, df_quintis, df_cobertura = _tabelas_fcu_renda_sinteticas()
    fig, _ = plots.plotar_barras_fcu_quintis_renda_5_0(
        df_fcu, df_quintis, df_cobertura
    )
    try:
        ax = fig.axes[0]
        por_texto = {t.get_text(): t for t in ax.texts}
        assert (
            mcolors.to_hex(por_texto["11,1%"].get_color()).upper()
            == config.COR_BARRA_LIMIAR.upper()
        )
        assert (
            mcolors.to_hex(por_texto["20.000"].get_color()).upper()
            == config.COR_BARRA_LIMIAR.upper()
        )
        assert (
            mcolors.to_hex(por_texto["Favelas e Comunidades Urbanas"].get_color()).upper()
            == config.COR_BARRA_LIMIAR.upper()
        )
        assert (
            mcolors.to_hex(por_texto["32,2%"].get_color()).upper()
            == config.COR_AMBAR_TEXTO.upper()
        )
        assert (
            mcolors.to_hex(por_texto["80.000"].get_color()).upper()
            == config.COR_AMBAR_TEXTO.upper()
        )
        assert (
            mcolors.to_hex(por_texto["Demais setores urbanos"].get_color()).upper()
            == config.COR_AMBAR_TEXTO.upper()
        )
    finally:
        plt.close(fig)


def test_barras_fcu_quintis_renda_rejeita_barra_sem_preenchimento() -> None:
    df_fcu, df_quintis, df_cobertura = _tabelas_fcu_renda_sinteticas()
    fig, _ = plots.plotar_barras_fcu_quintis_renda_5_0(
        df_fcu, df_quintis, df_cobertura
    )
    try:
        ax = fig.axes[0]
        ax.patches[0].set_facecolor("none")
        with pytest.raises(ValueError):
            plots.verificar_dados_fcu_quintis_renda_5_0(ax, df_fcu, df_quintis)
    finally:
        plt.close(fig)


def _tabela_criterios_equipamento_sintetica(
    pop_acima_800: tuple[int, int, int] = (100, 400, 650),
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "n_espacos": [200, 50, 20],
            "pop_acima_800": list(pop_acima_800),
            "pop_base": [1000, 1000, 1000],
            "n_setores": [40, 40, 40],
        }
    )


def test_barras_criterios_equipamento_6_0_valores_conhecidos() -> None:
    df = _tabela_criterios_equipamento_sintetica()
    fig, titulo = plots.plotar_barras_criterios_equipamento_6_0(df)
    try:
        assert titulo == (
            "Contando apenas os espaços com ao menos um tipo de equipamento mapeado, "
            "a parcela da população a mais de 800 m de uma praça ou parque "
            "passa de 10,0% para 40,0%; com dois ou mais tipos, para 65,0%"
        )
        ax = fig.axes[0]
        barras = sorted(ax.patches, key=lambda p: -p.get_y())
        assert [round(p.get_width(), 9) for p in barras] == [10.0, 40.0, 65.0]
        assert all(p.get_x() == 0.0 for p in barras)
        por_gid = {
            t.get_gid(): t.get_text()
            for t in fig.findobj(matplotlib.text.Text)
            if t.get_gid()
        }
        assert por_gid["valor_1"] == "40,0%"
        assert por_gid["pessoas_cab"] == "Pessoas\na mais de 800 m"
        assert por_gid["pessoas_2"] == "650"
        assert por_gid["rotulo_2"] == (
            "Com dois ou mais tipos de equipamento mapeado\n(20 espaços)"
        )
        assert por_gid["subtitulo"] == "Base: 1.000 pessoas em 40 setores urbanos com moradores"
    finally:
        plt.close(fig)


def test_barras_criterios_equipamento_6_0_rejeita_linha_menor_que_anterior() -> None:
    df = _tabela_criterios_equipamento_sintetica(pop_acima_800=(100, 400, 300))
    try:
        with pytest.raises(AssertionError):
            plots.plotar_barras_criterios_equipamento_6_0(df)
    finally:
        plt.close("all")


_N_ESP_PORTES_SINT = (20, 20, 10)
_N_COM_SINT = {
    "infantil": (2, 2, 4),
    "esporte": (2, 4, 5),
    "permanencia": (8, 4, 2),
    "iluminacao": (0, 2, 2),
}


def _tabela_presenca_sintetica(
    n_com: dict[str, tuple[int, int, int]] | None = None,
) -> pd.DataFrame:
    n_com = _N_COM_SINT if n_com is None else n_com
    portes = [*config.PORTES_ESPACOS_M2, "Total"]
    linhas = []
    for cat in config.CATEGORIAS_EQUIPAMENTOS:
        coms = [*n_com[cat], sum(n_com[cat])]
        esps = [*_N_ESP_PORTES_SINT, sum(_N_ESP_PORTES_SINT)]
        for porte, nc, ne in zip(portes, coms, esps, strict=True):
            linhas.append(
                {
                    "categoria": cat,
                    "porte": porte,
                    "n_espacos": ne,
                    "n_com": nc,
                    "percentual": 100.0 * nc / ne,
                }
            )
    return pd.DataFrame(linhas)


def test_heatmap_presenca_6_0_ordem_das_linhas() -> None:
    df = _tabela_presenca_sintetica()
    assert plots.ordenar_tipos_6_0(df) == ["permanencia", "esporte", "infantil", "iluminacao"]
    df_emp = _tabela_presenca_sintetica(
        {
            "infantil": (2, 2, 4),
            "esporte": (2, 4, 5),
            "permanencia": (4, 2, 2),
            "iluminacao": (0, 1, 2),
        }
    )
    assert plots.ordenar_tipos_6_0(df_emp) == ["esporte", "infantil", "permanencia", "iluminacao"]


def test_heatmap_presenca_6_0_contagem_e_titulo() -> None:
    assert plots.contar_maximo_parque_6_0(_tabela_presenca_sintetica()) == (3, 0)
    df_emp = _tabela_presenca_sintetica(
        {
            "infantil": (2, 2, 4),
            "esporte": (2, 4, 5),
            "permanencia": (4, 2, 2),
            "iluminacao": (0, 1, 2),
        }
    )
    assert plots.contar_maximo_parque_6_0(df_emp) == (3, 1)
    df_zero = _tabela_presenca_sintetica(
        {
            "infantil": (8, 2, 1),
            "esporte": (10, 4, 0),
            "permanencia": (8, 4, 1),
            "iluminacao": (4, 2, 0),
        }
    )
    assert plots.contar_maximo_parque_6_0(df_zero) == (0, 0)

    faixa_maior = plots._faixa_area_6_0(*config.PORTES_ESPACOS_M2["Parque"])
    assert faixa_maior == "10.000 m² ou mais"
    assert plots.titulo_heatmap_6_0(3, 0, 4) == (
        "Em 3 dos 4 tipos de equipamento mapeado, a maior proporção de espaços com o tipo "
        "está entre os espaços de 10.000 m² ou mais"
    )
    assert plots.titulo_heatmap_6_0(4, 0, 4) == (
        "Em todos os 4 tipos de equipamento mapeado, a maior proporção de espaços com o tipo "
        "está entre os espaços de 10.000 m² ou mais"
    )
    assert plots.titulo_heatmap_6_0(0, 0, 4) == (
        "Em nenhum dos 4 tipos de equipamento mapeado a maior proporção de espaços com o tipo "
        "está entre os espaços de 10.000 m² ou mais"
    )
    assert plots.titulo_heatmap_6_0(3, 1, 4) == (
        "Em 3 dos 4 tipos de equipamento mapeado, a maior proporção de espaços com o tipo "
        "está apenas entre os espaços de 10.000 m² ou mais; em 1, os espaços de "
        "10.000 m² ou mais empatam com ao menos um outro grupo de tamanho na maior proporção "
        "de espaços com o tipo"
    )
    with pytest.raises(ValueError):
        plots.titulo_heatmap_6_0(3, 2, 4)


def test_heatmap_presenca_6_0_cor_e_contraste() -> None:
    assert plots.ESCALA_MAX_PCT_HEATMAP_6_0 == 50.0
    assert plots.cor_celula_6_0(0) == "#e6f2ea"
    assert plots.cor_celula_6_0(0) == config.COR_HEATMAP_EQUIP_MIN.lower()
    assert plots.cor_celula_6_0(50) == "#1b5e3a"
    assert plots.cor_celula_6_0(50) == config.COR_HEATMAP_EQUIP_MAX.lower()
    for v in range(0, 50):
        assert plots._luminancia_6_0(plots.cor_celula_6_0(v)) > plots._luminancia_6_0(
            plots.cor_celula_6_0(v + 1)
        )
    with pytest.raises(ValueError):
        plots.cor_celula_6_0(50.1)
    with pytest.raises(ValueError):
        plots.cor_celula_6_0(100.0)
    with pytest.raises(ValueError):
        plots.cor_celula_6_0(-0.1)
    assert plots.razao_contraste_6_0("#000000", "#ffffff") == pytest.approx(21.0)
    assert plots.cor_texto_celula_6_0("#ffffff") == "#000000"
    assert plots.cor_texto_celula_6_0("#000000") == "#ffffff"
    assert plots.cor_texto_celula_6_0(plots.cor_celula_6_0(0)) == "#000000"
    assert plots.cor_texto_celula_6_0(plots.cor_celula_6_0(50)) == "#ffffff"
    for decimo in range(0, 501):
        fundo = plots.cor_celula_6_0(decimo / 10.0)
        assert plots.razao_contraste_6_0(plots.cor_texto_celula_6_0(fundo), fundo) >= 4.5


def test_heatmap_presenca_6_0_rejeita_tabela_invalida() -> None:
    df = _tabela_presenca_sintetica()
    with pytest.raises(KeyError):
        plots.validar_tabela_presenca_6_0(df.drop(columns=["n_com"]))
    df_pct = df.copy()
    df_pct.loc[0, "percentual"] = df_pct.loc[0, "percentual"] + 0.1
    with pytest.raises(ValueError):
        plots.validar_tabela_presenca_6_0(df_pct)
    df_soma = df.copy()
    total = df_soma["porte"] == "Total"
    df_soma.loc[total, "n_espacos"] = 51
    df_soma.loc[total, "percentual"] = 100.0 * df_soma.loc[total, "n_com"] / 51
    with pytest.raises(ValueError):
        plots.validar_tabela_presenca_6_0(df_soma)
    with pytest.raises(ValueError):
        plots.validar_tabela_presenca_6_0(df.iloc[1:])


def test_heatmap_presenca_6_0_textos_da_figura() -> None:
    df = _tabela_presenca_sintetica()
    fig, titulo = plots.plotar_heatmap_presenca_6_0(df)
    try:
        assert titulo == plots.titulo_heatmap_6_0(3, 0, 4)
        por_gid = {t.get_gid(): t.get_text() for t in fig.texts if t.get_gid()}
        assert por_gid["pct_esporte_Parque"] == "50,0%"
        assert por_gid["n_esporte_Parque"] == "5 de 10"
        assert por_gid["pct_infantil_Parque"] == "40,0%"
        assert por_gid["n_infantil_Parque"] == "4 de 10"
        assert por_gid["pct_iluminacao_Local"] == "0,0%"
        assert por_gid["n_iluminacao_Local"] == "0 de 20"
        assert por_gid["cab_n_Total"] == "50 espaços"
        assert por_gid["cab_col_Total"] == "Todos os espaços"
        assert por_gid["cab_grupo_tamanho"] == "Tamanho do espaço (área)"
        assert por_gid["cab_rotulos"] == "Tipo de equipamento mapeado"
        assert por_gid["subtitulo"] == "Base: 50 praças e parques mapeados no OpenStreetMap"
        legenda, alt = plots.montar_metadados_heatmap_presenca_6_0(df)
        assert titulo not in alt
        assert "Banco — 500 a menos de 2.500 m²: 40,0% (8 de 20)" in alt
        assert "porte" not in legenda.lower()
        assert "porte" not in alt.lower()
    finally:
        plt.close("all")

    df_alto = _tabela_presenca_sintetica(
        {
            "infantil": (2, 2, 6),
            "esporte": (2, 4, 5),
            "permanencia": (8, 4, 2),
            "iluminacao": (0, 2, 2),
        }
    )
    try:
        with pytest.raises(ValueError):
            plots.plotar_heatmap_presenca_6_0(df_alto)
    finally:
        plt.close("all")


def test_palavras_proibidas_6_0_rejeita_porte() -> None:
    with pytest.raises(AssertionError):
        plots._checar_palavras_proibidas_6_0("Espaços por porte")
    with pytest.raises(AssertionError):
        plots._checar_palavras_proibidas_6_0("Os portes são convenções")
    plots._checar_palavras_proibidas_6_0("Tamanho do espaço (área): 10.000 m² ou mais")


def _dados_populacao_1_0_sinteticos() -> pd.DataFrame:
    registros: list[dict[str, object]] = []
    for pop in range(10, 220, 10):
        registros.append({"sem_moradores": False, "is_fcu": True, "pop_total": pop})
    for i in range(21):
        registros.append({"sem_moradores": False, "is_fcu": False, "pop_total": 40 + 20 * i})
    registros.append({"sem_moradores": True, "is_fcu": True, "pop_total": 0})
    registros.append({"sem_moradores": True, "is_fcu": False, "pop_total": 0})
    return pd.DataFrame(registros)


def test_boxplot_populacao_1_0_quantis_conhecidos_e_layout() -> None:
    df = _dados_populacao_1_0_sinteticos()
    resumo = plots.resumir_populacao_setores_1_0(df)

    assert list(resumo.columns) == ["grupo", "setores", "mediana", "Q1", "Q3", "p5", "p95", "maior"]
    assert list(resumo["grupo"]) == ["Favelas e Comunidades Urbanas", "Demais setores urbanos"]
    assert list(resumo["setores"]) == [21, 21]
    assert list(resumo["mediana"]) == [pytest.approx(110.0), pytest.approx(240.0)]
    assert list(resumo["Q1"]) == [pytest.approx(60.0), pytest.approx(140.0)]
    assert list(resumo["Q3"]) == [pytest.approx(160.0), pytest.approx(340.0)]
    assert list(resumo["p5"]) == [pytest.approx(20.0), pytest.approx(60.0)]
    assert list(resumo["p95"]) == [pytest.approx(200.0), pytest.approx(420.0)]
    assert list(resumo["maior"]) == [210, 440]

    fig, titulo = plots.plotar_boxplot_populacao_1_0(df)
    try:
        assert "110 pessoas" in titulo and "240" in titulo
        ax = fig.axes[0]
        assert list(ax.get_xticks()) == [0.0, 100.0, 200.0, 300.0, 400.0, 500.0]
        assert ax.spines["bottom"].get_bounds() == (0.0, 500.0)

        linhas = {ln.get_gid(): ln for ln in ax.get_lines() if ln.get_gid()}
        assert list(linhas["whisker_fcu"].get_xdata()) == [
            pytest.approx(20.0),
            pytest.approx(200.0),
        ]
        assert list(linhas["iqr_fcu"].get_xdata()) == [pytest.approx(60.0), pytest.approx(160.0)]
        assert list(linhas["mediana_ponto_fcu"].get_xdata()) == [pytest.approx(110.0)]
        assert mcolors.to_hex(linhas["iqr_fcu"].get_color()).upper() == "#2B5C8F"

        assert list(linhas["whisker_demais"].get_xdata()) == [
            pytest.approx(60.0),
            pytest.approx(420.0),
        ]
        assert list(linhas["iqr_demais"].get_xdata()) == [
            pytest.approx(140.0),
            pytest.approx(340.0),
        ]
        assert list(linhas["mediana_ponto_demais"].get_xdata()) == [pytest.approx(240.0)]
        assert mcolors.to_hex(linhas["iqr_demais"].get_color()).upper() == "#E69F00"

        textos = {t.get_gid(): t for t in fig.findobj(plt.Text) if t.get_gid()}
        assert textos["mediana_texto_fcu"].get_text() == "110"
        assert textos["mediana_texto_demais"].get_text() == "240"
        assert textos["setores_texto_fcu"].get_text() == "21"
        assert textos["maior_texto_fcu"].get_text() == "210"
        assert textos["setores_texto_demais"].get_text() == "21"
        assert textos["maior_texto_demais"].get_text() == "440"
        assert "42 setores" in textos["subtitulo"].get_text()
        assert textos["rodape"].get_text() == "Fonte: IBGE, Censo Demográfico 2022 (V0001, CD_FCU)."

        for t in fig.findobj(plt.Text):
            if t.get_visible() and t.get_text().strip():
                assert mcolors.to_hex(t.get_color()).upper() in {"#000000", "#333333"}

        legenda, alt = plots.montar_metadados_boxplot_populacao_1_0(
            resumo,
            n_hab=42,
            pop_hab=7350,
            titulo=titulo,
        )
        assert titulo not in alt
        assert "percentil 5" in legenda and "maior setor" in legenda
    finally:
        plt.close(fig)


def test_boxplot_populacao_1_0_rejeita_artista_adulterado() -> None:
    df = _dados_populacao_1_0_sinteticos()
    resumo = plots.resumir_populacao_setores_1_0(df)
    fig, _ = plots.plotar_boxplot_populacao_1_0(df)
    try:
        ax = fig.axes[0]
        ponto = next(ln for ln in ax.get_lines() if ln.get_gid() == "mediana_ponto_fcu")
        ponto.set_xdata([999.0])
        with pytest.raises(AssertionError):
            plots.verificar_dados_boxplot_populacao_1_0(fig, resumo, n_hab=42, pop_hab=7350)
    finally:
        plt.close(fig)


def test_boxplot_populacao_1_0_titulo_inverso_e_empate() -> None:
    t_maior = plots.montar_titulo_boxplot_populacao_1_0(300.0, 250.0)
    assert "população mediana maior: 300 pessoas, ante 250" in t_maior
    t_empate = plots.montar_titulo_boxplot_populacao_1_0(250.0, 250.0)
    assert "a mesma população mediana" in t_empate


def test_cobertura_dados_1_0_rodape_novo() -> None:
    registros: list[dict[str, object]] = [
        {
            "sem_moradores": False,
            "pop_total": 20,
            "sigilo_renda": i < 2,
            "sigilo_0_14": i == 2,
            "sigilo_60_mais": i == 3,
        }
        for i in range(4)
    ]
    for _ in range(36):
        registros.append(
            {
                "sem_moradores": False,
                "pop_total": 100,
                "sigilo_renda": False,
                "sigilo_0_14": False,
                "sigilo_60_mais": False,
            }
        )
    registros.append(
        {
            "sem_moradores": True,
            "pop_total": 0,
            "sigilo_renda": False,
            "sigilo_0_14": False,
            "sigilo_60_mais": False,
        }
    )
    df = pd.DataFrame(registros)
    fig, _ = plots.plotar_cobertura_dados_1_0(df)
    try:
        plots.verificar_texto_figura(fig)
        rodapes = [
            t.get_text()
            for t in fig.texts
            if "IBGE, Censo Demográfico 2022" in t.get_text()
        ]
        assert rodapes == [
            "Fonte: IBGE, Censo Demográfico 2022 (V0001, V01031–33, V01040–41, V06004)."
        ]
        assert "EPSG" not in rodapes[0].upper()
    finally:
        plt.close(fig)
