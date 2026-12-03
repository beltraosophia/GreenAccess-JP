"""Testes unitários e de consistência dos indicadores de proximidade por recorte e bairro."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from greenaccess_jp import config, indicadores


def _df_base_sintetico() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "CD_SETOR": ["s1", "s2", "s3", "s4", "s5"],
            "NM_BAIRRO": [
                "Centro",
                "Manaíra",
                "Centro",
                config.BAIRRO_NULO_ROTULO,
                "Manaíra",
            ],
            "is_fcu": [False, True, False, True, False],
            "pop_total": [100, 100, 200, 50, 0],
            "sem_moradores": [False, False, False, False, True],
            "pop_0_14": [20.0, np.nan, 80.0, 10.0, 0.0],
            "sigilo_0_14": [False, True, False, False, False],
            "pop_60_mais": [10.0, 30.0, np.nan, 5.0, 0.0],
            "sigilo_60_mais": [False, False, True, False, False],
            "dist_min_m": [300.0, 900.0, 500.0, 850.0, 1000.0],
        }
    )


def test_limites_exatos_400_e_800_nao_ficam_acima() -> None:
    df = pd.DataFrame(
        {
            "pop_total": [100, 100, 100, 100],
            "dist_min_m": [400.0, 400.1, 800.0, 800.1],
            "sem_moradores": [False, False, False, False],
        }
    )

    res = indicadores.agregar_indicadores_proximidade(df, col_pop="pop_total")

    assert len(res) == 1
    linha = res.iloc[0]
    assert linha["n_setores"] == 4
    assert linha["pop_base"] == 400
    assert linha["pop_acima_400"] == 300
    assert linha["pct_acima_400"] == pytest.approx(75.0)
    assert linha["pop_acima_800"] == 100
    assert linha["pct_acima_800"] == pytest.approx(25.0)


def test_sigilo_exclui_setor_do_grupo_e_mantem_no_total() -> None:
    df = pd.DataFrame(
        {
            "is_fcu": [False, True, False],
            "pop_total": [100, 100, 200],
            "sem_moradores": [False, False, False],
            "pop_0_14": [20.0, np.nan, 80.0],
            "sigilo_0_14": [False, True, False],
            "pop_60_mais": [10.0, 30.0, np.nan],
            "sigilo_60_mais": [False, False, True],
            "dist_min_m": [300.0, 900.0, 500.0],
        }
    )

    recortes = indicadores.tabela_indicadores_recortes(df)

    assert list(recortes["recorte"]) == [
        "Total",
        "0–14 anos",
        "60+ anos",
        "FCU",
        "Demais setores urbanos",
    ]
    total = recortes.iloc[0]
    assert total["n_setores"] == 3
    assert total["pop_base"] == 400
    assert total["pop_acima_400"] == 300
    assert total["pct_acima_400"] == pytest.approx(75.0)
    assert total["pop_acima_800"] == 100
    assert total["pct_acima_800"] == pytest.approx(25.0)

    faixa_0_14 = recortes.iloc[1]
    assert faixa_0_14["n_setores"] == 2
    assert faixa_0_14["pop_base"] == 100
    assert faixa_0_14["pop_acima_400"] == 80
    assert faixa_0_14["pct_acima_400"] == pytest.approx(80.0)
    assert faixa_0_14["pop_acima_800"] == 0
    assert faixa_0_14["pct_acima_800"] == pytest.approx(0.0)

    faixa_60_mais = recortes.iloc[2]
    assert faixa_60_mais["n_setores"] == 2
    assert faixa_60_mais["pop_base"] == 40
    assert faixa_60_mais["pop_acima_400"] == 30
    assert faixa_60_mais["pct_acima_400"] == pytest.approx(75.0)
    assert faixa_60_mais["pop_acima_800"] == 30
    assert faixa_60_mais["pct_acima_800"] == pytest.approx(75.0)


def test_setor_sem_moradores_excluido_mesmo_com_mascara_positiva() -> None:
    df = pd.DataFrame(
        {
            "is_fcu": [False, False],
            "pop_total": [50, 0],
            "sem_moradores": [False, True],
            "pop_0_14": [10.0, 0.0],
            "sigilo_0_14": [False, False],
            "pop_60_mais": [5.0, 0.0],
            "sigilo_60_mais": [False, False],
            "dist_min_m": [100.0, 900.0],
        }
    )

    # Máscara inclui propositalmente a linha sem moradores para testar o filtro obrigatório.
    res = indicadores.agregar_indicadores_proximidade(
        df, col_pop="pop_total", mascara_validade=[True, True]
    )
    assert res.iloc[0]["n_setores"] == 1
    assert res.iloc[0]["pop_base"] == 50
    assert res.iloc[0]["pop_acima_400"] == 0
    assert res.iloc[0]["pop_acima_800"] == 0

    recortes = indicadores.tabela_indicadores_recortes(df)
    assert recortes.loc[recortes["recorte"] == "0–14 anos", "n_setores"].iloc[0] == 1


def test_particao_fcu_demais_e_soma_bairros_igual_total() -> None:
    df = _df_base_sintetico()
    recortes = indicadores.tabela_indicadores_recortes(df)
    bairros = indicadores.tabela_indicadores_bairros(df)

    total = recortes.loc[recortes["recorte"] == "Total"].iloc[0]
    fcu = recortes.loc[recortes["recorte"] == "FCU"].iloc[0]
    demais = recortes.loc[recortes["recorte"] == "Demais setores urbanos"].iloc[0]

    assert total["n_setores"] == 4
    assert total["pop_base"] == 450
    assert total["pop_acima_400"] == 350
    assert total["pop_acima_800"] == 150

    for col in ("n_setores", "pop_base", "pop_acima_400", "pop_acima_800"):
        assert fcu[col] + demais[col] == total[col]
        assert bairros[col].sum() == total[col]

    indicadores.verificar_indicadores(df, recortes, bairros)


def test_denominador_zero_devolve_nan() -> None:
    df_vazio = pd.DataFrame(
        {
            "pop_total": [0],
            "dist_min_m": [900.0],
            "sem_moradores": [True],
        }
    )
    res_vazio = indicadores.agregar_indicadores_proximidade(df_vazio, col_pop="pop_total")
    assert res_vazio.iloc[0]["n_setores"] == 0
    assert res_vazio.iloc[0]["pop_base"] == 0
    assert np.isnan(res_vazio.iloc[0]["pct_acima_400"])
    assert np.isnan(res_vazio.iloc[0]["pct_acima_800"])

    df_grupo_zero = pd.DataFrame(
        {
            "NM_BAIRRO": ["Bairro Sem Crianças"],
            "is_fcu": [False],
            "pop_total": [120],
            "sem_moradores": [False],
            "pop_0_14": [0.0],
            "sigilo_0_14": [False],
            "pop_60_mais": [30.0],
            "sigilo_60_mais": [False],
            "dist_min_m": [900.0],
        }
    )
    recortes = indicadores.tabela_indicadores_recortes(df_grupo_zero)
    bairros = indicadores.tabela_indicadores_bairros(df_grupo_zero)
    linha_0_14 = recortes.loc[recortes["recorte"] == "0–14 anos"].iloc[0]
    assert linha_0_14["n_setores"] == 1
    assert linha_0_14["pop_base"] == 0
    assert np.isnan(linha_0_14["pct_acima_400"])
    assert np.isnan(linha_0_14["pct_acima_800"])
    indicadores.verificar_indicadores(df_grupo_zero, recortes, bairros)


def test_ordenacao_bairros_com_empate_e_bairro_pequeno_presente() -> None:
    df = pd.DataFrame(
        {
            "NM_BAIRRO": [
                "Bairro A",
                "Bairro A",
                "Bairro C",
                "Bairro C",
                "Bairro Z",
                "Bairro Z",
                "Vila Pequena",
            ],
            "pop_total": [100, 100, 100, 200, 100, 100, 3],
            "sem_moradores": [False] * 7,
            "dist_min_m": [900.0, 100.0, 900.0, 100.0, 900.0, 100.0, 50.0],
        }
    )

    bairros = indicadores.tabela_indicadores_bairros(df)

    assert list(bairros["NM_BAIRRO"]) == ["Bairro C", "Bairro A", "Bairro Z", "Vila Pequena"]
    pequeno = bairros.iloc[-1]
    assert pequeno["n_setores"] == 1
    assert pequeno["pop_base"] == 3


def test_verificar_indicadores_rejeita_soma_adulterada() -> None:
    df = _df_base_sintetico()
    recortes = indicadores.tabela_indicadores_recortes(df)
    bairros = indicadores.tabela_indicadores_bairros(df)

    recortes_fcu = recortes.copy()
    recortes_fcu.loc[recortes_fcu["recorte"] == "FCU", "pop_acima_800"] += 1
    with pytest.raises(AssertionError):
        indicadores.verificar_indicadores(df, recortes_fcu, bairros)

    bairros_soma = bairros.copy()
    bairros_soma.loc[0, "pop_base"] += 1
    with pytest.raises(AssertionError):
        indicadores.verificar_indicadores(df, recortes, bairros_soma)

    recortes_pct = recortes.copy()
    recortes_pct.loc[recortes_pct["recorte"] == "Total", "pct_acima_400"] = 0.0
    with pytest.raises(AssertionError):
        indicadores.verificar_indicadores(df, recortes_pct, bairros)

    recortes_num = recortes.copy()
    recortes_num.loc[recortes_num["recorte"] == "FCU", "pop_acima_400"] = (
        recortes_num.loc[recortes_num["recorte"] == "FCU", "pop_base"] + 1
    )
    with pytest.raises(AssertionError):
        indicadores.verificar_indicadores(df, recortes_num, bairros)


def test_coluna_ausente_levanta_erro() -> None:
    df = _df_base_sintetico()

    with pytest.raises(KeyError):
        indicadores.agregar_indicadores_proximidade(
            df.drop(columns=["dist_min_m"]), col_pop="pop_total"
        )
    with pytest.raises(KeyError):
        indicadores.tabela_indicadores_recortes(df.drop(columns=["sigilo_0_14"]))
    with pytest.raises(KeyError):
        indicadores.tabela_indicadores_bairros(df.drop(columns=["NM_BAIRRO"]))


def test_distancia_nula_na_base_levanta_value_error() -> None:
    df = pd.DataFrame(
        {
            "pop_total": [100, 50],
            "dist_min_m": [np.nan, 300.0],
            "sem_moradores": [False, False],
        }
    )

    with pytest.raises(ValueError):
        indicadores.agregar_indicadores_proximidade(df, col_pop="pop_total")


def test_verificar_indicadores_rejeita_numerador_0_14_adulterado() -> None:
    df = pd.DataFrame(
        {
            "NM_BAIRRO": ["Centro", "Manaíra"],
            "is_fcu": [False, True],
            "pop_total": [100, 100],
            "sem_moradores": [False, False],
            "pop_0_14": [40.0, 60.0],
            "sigilo_0_14": [False, False],
            "pop_60_mais": [50.0, 50.0],
            "sigilo_60_mais": [False, False],
            "dist_min_m": [300.0, 900.0],
        }
    )
    recortes = indicadores.tabela_indicadores_recortes(df)
    bairros = indicadores.tabela_indicadores_bairros(df)

    adulterada = recortes.copy()
    mask_0_14 = adulterada["recorte"] == indicadores.ROTULO_0_14
    adulterada.loc[mask_0_14, "pop_acima_800"] = 50
    adulterada.loc[mask_0_14, "pct_acima_800"] = 50.0
    with pytest.raises(AssertionError):
        indicadores.verificar_indicadores(df, adulterada, bairros)


def test_verificar_indicadores_rejeita_numerador_60_mais_adulterado() -> None:
    df = pd.DataFrame(
        {
            "NM_BAIRRO": ["Centro", "Manaíra"],
            "is_fcu": [False, True],
            "pop_total": [100, 100],
            "sem_moradores": [False, False],
            "pop_0_14": [40.0, 60.0],
            "sigilo_0_14": [False, False],
            "pop_60_mais": [50.0, 50.0],
            "sigilo_60_mais": [False, False],
            "dist_min_m": [300.0, 500.0],
        }
    )
    recortes = indicadores.tabela_indicadores_recortes(df)
    bairros = indicadores.tabela_indicadores_bairros(df)

    adulterada = recortes.copy()
    mask_60 = adulterada["recorte"] == indicadores.ROTULO_60_MAIS
    adulterada.loc[mask_60, "pop_acima_400"] = 40
    adulterada.loc[mask_60, "pct_acima_400"] = 40.0
    with pytest.raises(AssertionError):
        indicadores.verificar_indicadores(df, adulterada, bairros)


def test_dados_reais_camada_proximidade() -> None:
    caminho = config.PROCESSED_DIR / "setores_proximidade_31985.gpkg"
    if not caminho.exists():
        pytest.skip("Camada de proximidade ausente.")

    gdf = gpd.read_file(caminho)
    recortes = indicadores.tabela_indicadores_recortes(gdf)
    bairros = indicadores.tabela_indicadores_bairros(gdf)

    indicadores.verificar_indicadores(gdf, recortes, bairros)

    mask_hab = ~gdf["sem_moradores"]
    mask_400 = gdf["dist_min_m"] > config.LIMIARES_DISTANCIA_M[0]
    mask_800 = gdf["dist_min_m"] > config.LIMIARES_DISTANCIA_M[1]

    esperados = (
        (indicadores.ROTULO_TOTAL, mask_hab, "pop_total"),
        (indicadores.ROTULO_0_14, mask_hab & (~gdf["sigilo_0_14"]), "pop_0_14"),
        (indicadores.ROTULO_60_MAIS, mask_hab & (~gdf["sigilo_60_mais"]), "pop_60_mais"),
        (indicadores.ROTULO_FCU, mask_hab & gdf["is_fcu"], "pop_total"),
    )
    for rotulo, mask_grupo, col_pop in esperados:
        pop_base_esp = int(gdf.loc[mask_grupo, col_pop].sum())
        pop_400_esp = int(gdf.loc[mask_grupo & mask_400, col_pop].sum())
        pop_800_esp = int(gdf.loc[mask_grupo & mask_800, col_pop].sum())

        linha = recortes.loc[recortes["recorte"] == rotulo].iloc[0]
        assert linha["n_setores"] == int(mask_grupo.sum())
        assert linha["pop_base"] == pop_base_esp
        assert linha["pop_acima_400"] == pop_400_esp
        assert linha["pop_acima_800"] == pop_800_esp
        assert linha["pct_acima_400"] == pytest.approx(100.0 * pop_400_esp / pop_base_esp)
        assert linha["pct_acima_800"] == pytest.approx(100.0 * pop_800_esp / pop_base_esp)
