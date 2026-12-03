"""Testes sintéticos dos cenários de proximidade por estrutura e verificações."""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from greenaccess_jp import cenarios_estrutura, config, equipamentos, proximidade


def _montar_setores_base(
    coords_xy: list[tuple[float, float]],
    populacoes: list[int],
    sem_moradores: list[bool],
    espacos: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    ids = [f"25075070500{i:04d}" for i in range(1, len(coords_xy) + 1)]
    geoms = [box(x - 5.0, y - 5.0, x + 5.0, y + 5.0) for x, y in coords_xy]
    pontos = gpd.GeoDataFrame(
        {"CD_SETOR": ids},
        geometry=gpd.points_from_xy([x for x, _ in coords_xy], [y for _, y in coords_xy]),
        crs=config.CRS_METRICO,
    )
    prox = proximidade.distancia_ao_espaco_mais_proximo(
        pontos=pontos,
        espacos=espacos,
        col_id_ponto="CD_SETOR",
        col_id_espaco="id_espaco",
        col_area_espaco="area_m2",
    )
    faixas = proximidade.classificar_faixa(prox["dist_min_m"])
    return gpd.GeoDataFrame(
        {
            "CD_SETOR": ids,
            "x_ponto": [float(x) for x, _ in coords_xy],
            "y_ponto": [float(y) for _, y in coords_xy],
            "pop_total": populacoes,
            "sem_moradores": sem_moradores,
            "id_espaco_prox": prox["id_espaco_prox"].to_numpy(),
            "dist_min_m": prox["dist_min_m"].to_numpy(dtype=float),
            "faixa_distancia": faixas,
        },
        geometry=geoms,
        crs=config.CRS_METRICO,
    )


def test_aninhamento_monotonicidade_mudanca_de_faixa_e_tabelas() -> None:
    espacos = gpd.GeoDataFrame(
        {
            "id_espaco": [1, 2, 3],
            "porte": ["Local", "de Bairro", "Parque"],
            "area_m2": [1000.0, 4000.0, 12000.0],
            "tem_infantil": [False, True, True],
            "tem_esporte": [False, False, True],
            "tem_permanencia": [False, False, False],
            "tem_iluminacao": [False, False, False],
            "n_infantil": [0, 1, 1],
            "n_esporte": [0, 0, 1],
            "n_permanencia": [0, 0, 0],
            "n_iluminacao": [0, 0, 0],
            "score_estrutura": [0, 1, 2],
        },
        geometry=[
            box(90.0, -10.0, 110.0, 10.0),
            box(590.0, -10.0, 610.0, 10.0),
            box(1090.0, -10.0, 1110.0, 10.0),
        ],
        crs=config.CRS_METRICO,
    )
    setores = _montar_setores_base(
        coords_xy=[(0.0, 0.0), (500.0, 0.0), (1000.0, 0.0), (0.0, 0.0)],
        populacoes=[100, 200, 300, 0],
        sem_moradores=[False, False, False, True],
        espacos=espacos,
    )

    res = cenarios_estrutura.calcular_cenarios_estrutura(setores, espacos)

    assert list(res["dist_min_m"]) == [90.0, 90.0, 90.0, 90.0]
    assert list(res["dist_min_m_B"]) == [590.0, 90.0, 90.0, 590.0]
    assert list(res["dist_min_m_C"]) == [1090.0, 590.0, 90.0, 1090.0]
    assert (res["dist_min_m_B"] >= res["dist_min_m"]).all()
    assert (res["dist_min_m_C"] >= res["dist_min_m_B"]).all()

    assert list(res["faixa_distancia"].astype(str)) == [
        "ate_400",
        "ate_400",
        "ate_400",
        "ate_400",
    ]
    assert list(res["faixa_distancia_B"].astype(str)) == [
        "400_800",
        "ate_400",
        "ate_400",
        "400_800",
    ]
    assert list(res["faixa_distancia_C"].astype(str)) == [
        "acima_800",
        "400_800",
        "ate_400",
        "acima_800",
    ]

    tab_cen = cenarios_estrutura.tabela_indicadores_cenarios(res)
    idx_cen = tab_cen.set_index("cenario")
    assert int(idx_cen.loc["A", "n_setores"]) == 3
    assert int(idx_cen.loc["A", "pop_base"]) == 600
    assert int(idx_cen.loc["A", "pop_acima_400"]) == 0
    assert int(idx_cen.loc["A", "pop_acima_800"]) == 0
    assert int(idx_cen.loc["B", "pop_acima_400"]) == 100
    assert int(idx_cen.loc["B", "pop_acima_800"]) == 0
    assert int(idx_cen.loc["C", "pop_acima_400"]) == 300
    assert float(idx_cen.loc["C", "pct_acima_400"]) == 50.0
    assert int(idx_cen.loc["C", "pop_acima_800"]) == 100

    tab_mud = cenarios_estrutura.tabela_mudanca_faixa_cenarios(res)
    idx_mud = tab_mud.set_index("cenario")
    assert int(idx_mud.loc["B", "n_setores_base"]) == 3
    assert int(idx_mud.loc["B", "n_setores_mudaram"]) == 1
    assert int(idx_mud.loc["B", "pop_mudou"]) == 100
    assert int(idx_mud.loc["C", "n_setores_mudaram"]) == 2
    assert int(idx_mud.loc["C", "pop_mudou"]) == 300
    assert float(idx_mud.loc["C", "pct_pop_mudou"]) == 50.0

    cenarios_estrutura.verificar_cenarios_estrutura(
        res,
        espacos,
        tabela_cenarios=tab_cen,
        tabela_mudanca=tab_mud,
    )


def test_faixas_limiares_exatos_400_0_e_800_0() -> None:
    espacos = gpd.GeoDataFrame(
        {
            "id_espaco": [1, 2, 3],
            "porte": ["Local", "Local", "Parque"],
            "area_m2": [600.0, 700.0, 15000.0],
            "score_estrutura": [0, 1, 2],
        },
        geometry=[
            box(-10.0, -10.0, 0.0, 10.0),
            box(400.0, -10.0, 420.0, 10.0),
            box(800.0, -10.0, 820.0, 10.0),
        ],
        crs=config.CRS_METRICO,
    )
    setores = _montar_setores_base(
        coords_xy=[(0.0, 0.0), (-0.5, 0.0)],
        populacoes=[50, 50],
        sem_moradores=[False, False],
        espacos=espacos,
    )
    res = cenarios_estrutura.calcular_cenarios_estrutura(setores, espacos)

    assert list(res["dist_min_m_B"]) == [400.0, 400.5]
    assert list(res["faixa_distancia_B"].astype(str)) == ["ate_400", "400_800"]
    assert list(res["dist_min_m_C"]) == [800.0, 800.5]
    assert list(res["faixa_distancia_C"].astype(str)) == ["400_800", "acima_800"]

    cenarios_estrutura.verificar_cenarios_estrutura(res, espacos)


def test_cenario_vazio_levanta_erro() -> None:
    espacos_sem_b = gpd.GeoDataFrame(
        {
            "id_espaco": [1],
            "porte": ["Local"],
            "area_m2": [1000.0],
            "score_estrutura": [0],
        },
        geometry=[box(0.0, 0.0, 20.0, 50.0)],
        crs=config.CRS_METRICO,
    )
    setores = _montar_setores_base(
        coords_xy=[(50.0, 25.0)],
        populacoes=[100],
        sem_moradores=[False],
        espacos=espacos_sem_b,
    )
    with pytest.raises(ValueError):
        cenarios_estrutura.calcular_cenarios_estrutura(setores, espacos_sem_b)

    espacos_sem_c = espacos_sem_b.copy()
    espacos_sem_c["score_estrutura"] = [1]
    with pytest.raises(ValueError):
        cenarios_estrutura.calcular_cenarios_estrutura(setores, espacos_sem_c)


def test_verificacao_detecta_violacoes_com_assertion_error_e_key_error() -> None:
    espacos = gpd.GeoDataFrame(
        {
            "id_espaco": [1, 2],
            "porte": ["Local", "Parque"],
            "area_m2": [1000.0, 12000.0],
            "score_estrutura": [0, 2],
        },
        geometry=[
            box(50.0, -10.0, 70.0, 10.0),
            box(500.0, -10.0, 520.0, 10.0),
        ],
        crs=config.CRS_METRICO,
    )
    setores = _montar_setores_base(
        coords_xy=[(0.0, 0.0)],
        populacoes=[120],
        sem_moradores=[False],
        espacos=espacos,
    )
    res = cenarios_estrutura.calcular_cenarios_estrutura(setores, espacos)
    cenarios_estrutura.verificar_cenarios_estrutura(res, espacos)

    res_a_alterado = res.copy()
    res_a_alterado["dist_min_m"] = res_a_alterado["dist_min_m"] + 1e-6
    with pytest.raises(AssertionError):
        cenarios_estrutura.verificar_cenarios_estrutura(res_a_alterado, espacos)

    res_b_menor = res.copy()
    res_b_menor["dist_min_m_B"] = 10.0
    with pytest.raises(AssertionError):
        cenarios_estrutura.verificar_cenarios_estrutura(res_b_menor, espacos)

    res_faixa_errada = res.copy()
    res_faixa_errada["faixa_distancia_B"] = pd.Categorical(
        ["ate_400"],
        categories=list(proximidade.CATEGORIAS_FAIXAS_DISTANCIA),
        ordered=True,
    )
    with pytest.raises(AssertionError):
        cenarios_estrutura.verificar_cenarios_estrutura(res_faixa_errada, espacos)

    espacos_score_invalido = espacos.copy()
    espacos_score_invalido.loc[0, "score_estrutura"] = 5
    with pytest.raises(AssertionError):
        cenarios_estrutura.verificar_cenarios_estrutura(res, espacos_score_invalido)

    with pytest.raises(KeyError):
        cenarios_estrutura.verificar_cenarios_estrutura(
            res.drop(columns=["dist_min_m_B"]),
            espacos,
        )


def test_tabela_indicadores_cenarios_preserva_dtypes_contagem_e_percentuais() -> None:
    """Verifica que contagens saem inteiras e percentuais continuam float."""
    df = pd.DataFrame(
        {
            "pop_total": [100, 200, 100, 50],
            "sem_moradores": [False, False, False, True],
            "dist_min_m": [100.0, 200.0, 500.0, 1000.0],
            config.COL_DIST_CENARIO_B: [100.0, 500.0, 900.0, 1000.0],
            config.COL_DIST_CENARIO_C: [500.0, 900.0, 1000.0, 1000.0],
        }
    )

    tab = cenarios_estrutura.tabela_indicadores_cenarios(df)

    for col in ("n_setores", "pop_base", "pop_acima_400", "pop_acima_800"):
        assert pd.api.types.is_integer_dtype(tab[col].dtype)
    for col in ("pct_acima_400", "pct_acima_800"):
        assert pd.api.types.is_float_dtype(tab[col].dtype)

    assert list(tab["n_setores"]) == [3, 3, 3]
    assert list(tab["pop_base"]) == [400, 400, 400]
    assert list(tab["pop_acima_400"]) == [100, 300, 400]
    assert list(tab["pop_acima_800"]) == [0, 100, 300]
    assert list(tab["pct_acima_400"]) == pytest.approx([25.0, 75.0, 100.0])
    assert list(tab["pct_acima_800"]) == pytest.approx([0.0, 25.0, 75.0])


def test_sensibilidade_so_intersecao_remove_de_b_e_sem_iluminacao_remove_de_c() -> None:
    """Verifica caso sintético em que só interseção altera B e sem iluminação altera C."""
    espacos_base = gpd.GeoDataFrame(
        {
            "id_espaco": ["E1", "E2", "E3"],
            "area_m2": [100.0, 100.0, 100.0],
        },
        geometry=[
            box(0.0, 0.0, 10.0, 10.0),
            box(600.0, 0.0, 610.0, 10.0),
            box(2000.0, 0.0, 2010.0, 10.0),
        ],
        crs=config.CRS_METRICO,
    )
    gdf_eq = gpd.GeoDataFrame(
        {
            "osm_uid": ["node/1", "node/2", "node/3", "node/4", "node/5"],
            "categorias": [
                ["infantil"],
                ["esporte"],
                ["permanencia"],
                ["infantil"],
                ["iluminacao"],
            ],
        },
        geometry=[
            box(2.0, 2.0, 4.0, 4.0),
            box(6.0, 2.0, 8.0, 4.0),
            box(620.0, 2.0, 622.0, 4.0),
            box(2002.0, 2.0, 2004.0, 4.0),
            box(2006.0, 2.0, 2008.0, 4.0),
        ],
        crs=config.CRS_METRICO,
    )

    esp_padrao, _, _ = equipamentos.associar_equipamentos_espacos(
        espacos_base, gdf_eq, buffer_m=config.BUFFER_EQUIPAMENTOS_M
    )
    esp_inter, _, _ = equipamentos.associar_equipamentos_espacos(
        espacos_base, gdf_eq, buffer_m=0.0
    )
    cols_sem_ilum = [v for k, v in config.COLS_PRESENCA_EQUIPAMENTOS.items() if k != "iluminacao"]
    esp_sem_ilum = esp_padrao.copy()
    esp_sem_ilum[config.COL_SCORE_ESTRUTURA] = esp_sem_ilum[cols_sem_ilum].astype(int).sum(axis=1)

    assert list(esp_padrao[config.COL_SCORE_ESTRUTURA]) == [2, 1, 2]
    assert list(esp_inter[config.COL_SCORE_ESTRUTURA]) == [2, 0, 2]
    assert list(esp_sem_ilum[config.COL_SCORE_ESTRUTURA]) == [2, 1, 1]

    setores = _montar_setores_base(
        coords_xy=[(100.0, 5.0), (510.0, 5.0), (2100.0, 5.0), (5000.0, 5.0)],
        populacoes=[100, 300, 600, 50],
        sem_moradores=[False, False, False, True],
        espacos=espacos_base,
    )
    tab = cenarios_estrutura.tabela_sensibilidade_estrutura(
        setores=setores,
        espacos_por_variante={
            "padrão": esp_padrao,
            "só interseção": esp_inter,
            "sem iluminação": esp_sem_ilum,
        },
        variante_padrao="padrão",
    )

    assert len(tab) == 6
    assert set(tab["cenario"]) == {"B", "C"}
    for col in ("n_espacos", "n_setores", "pop_base", "pop_acima_400", "pop_acima_800"):
        assert pd.api.types.is_integer_dtype(tab[col].dtype)
    for col in ("pct_acima_400", "pct_acima_800"):
        assert pd.api.types.is_float_dtype(tab[col].dtype)

    esperado = {
        ("padrão", "B"): (3, 3, 1000, 0, 0.0, 0, 0.0),
        ("padrão", "C"): (2, 3, 1000, 300, 30.0, 0, 0.0),
        ("só interseção", "B"): (2, 3, 1000, 300, 30.0, 0, 0.0),
        ("só interseção", "C"): (2, 3, 1000, 300, 30.0, 0, 0.0),
        ("sem iluminação", "B"): (3, 3, 1000, 0, 0.0, 0, 0.0),
        ("sem iluminação", "C"): (1, 3, 1000, 900, 90.0, 600, 60.0),
    }
    for idx_chave, vals in esperado.items():
        sub = tab.loc[(tab["variante"] == idx_chave[0]) & (tab["cenario"] == idx_chave[1])]
        assert len(sub) == 1
        assert int(sub["n_espacos"].iloc[0]) == vals[0]
        assert int(sub["n_setores"].iloc[0]) == vals[1]
        assert int(sub["pop_base"].iloc[0]) == vals[2]
        assert int(sub["pop_acima_400"].iloc[0]) == vals[3]
        assert float(sub["pct_acima_400"].iloc[0]) == pytest.approx(vals[4])
        assert int(sub["pop_acima_800"].iloc[0]) == vals[5]
        assert float(sub["pct_acima_800"].iloc[0]) == pytest.approx(vals[6])


def test_sensibilidade_variante_padrao_reproduz_tabela_cenarios() -> None:
    """Verifica reprodução exata da tabela de cenários e erro em caso de divergência."""
    esp_padrao = gpd.GeoDataFrame(
        {
            "id_espaco": ["E1", "E2"],
            "area_m2": [100.0, 100.0],
            config.COL_SCORE_ESTRUTURA: [2, 1],
        },
        geometry=[
            box(0.0, 0.0, 10.0, 10.0),
            box(500.0, 0.0, 510.0, 10.0),
        ],
        crs=config.CRS_METRICO,
    )
    setores = _montar_setores_base(
        coords_xy=[(100.0, 5.0), (450.0, 5.0), (950.0, 5.0)],
        populacoes=[200, 300, 500],
        sem_moradores=[False, False, False],
        espacos=esp_padrao,
    )
    setores_cen = cenarios_estrutura.calcular_cenarios_estrutura(setores, esp_padrao)
    df_cenarios = cenarios_estrutura.tabela_indicadores_cenarios(setores_cen)

    tab = cenarios_estrutura.tabela_sensibilidade_estrutura(
        setores=setores,
        espacos_por_variante={"padrão": esp_padrao},
        tabela_cenarios=df_cenarios,
        variante_padrao="padrão",
    )

    assert list(tab["cenario"]) == ["B", "C"]
    assert list(tab["n_espacos"]) == [2, 1]
    assert list(tab["pop_base"]) == [1000, 1000]
    assert list(tab["pop_acima_400"]) == [500, 800]
    assert list(tab["pop_acima_800"]) == [0, 500]
    assert list(tab["pct_acima_400"]) == pytest.approx([50.0, 80.0])
    assert list(tab["pct_acima_800"]) == pytest.approx([0.0, 50.0])

    ref_bc = df_cenarios.loc[df_cenarios["cenario"].isin(("B", "C"))].reset_index(drop=True)
    for col in ("n_setores", "pop_base", "pop_acima_400", "pop_acima_800"):
        assert list(tab[col]) == list(ref_bc[col])
    for col in ("pct_acima_400", "pct_acima_800"):
        assert list(tab[col]) == list(ref_bc[col])

    df_cen_adulterada = df_cenarios.copy()
    df_cen_adulterada.loc[df_cen_adulterada["cenario"] == "B", "pop_acima_400"] += 1
    with pytest.raises(AssertionError):
        cenarios_estrutura.tabela_sensibilidade_estrutura(
            setores=setores,
            espacos_por_variante={"padrão": esp_padrao},
            tabela_cenarios=df_cen_adulterada,
            variante_padrao="padrão",
        )

    esp_divergente = esp_padrao.copy()
    esp_divergente[config.COL_SCORE_ESTRUTURA] = [2, 2]
    with pytest.raises(AssertionError):
        cenarios_estrutura.tabela_sensibilidade_estrutura(
            setores=setores,
            espacos_por_variante={"padrão": esp_divergente},
            tabela_cenarios=df_cenarios,
            variante_padrao="padrão",
        )

    esp_sem_c = esp_padrao.copy()
    esp_sem_c[config.COL_SCORE_ESTRUTURA] = [1, 1]
    with pytest.raises(ValueError, match="Cenário C"):
        cenarios_estrutura.tabela_sensibilidade_estrutura(
            setores=setores,
            espacos_por_variante={"padrão": esp_padrao, "sem_c": esp_sem_c},
            tabela_cenarios=df_cenarios,
            variante_padrao="padrão",
        )
