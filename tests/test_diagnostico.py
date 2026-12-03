"""Testes unitários e de conferência para o módulo de diagnóstico de extremos."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point, Polygon, box

from greenaccess_jp import config, diagnostico, indicadores


def _criar_descartados(
    registros: list[dict],
    crs: str | None = config.CRS_METRICO,
) -> gpd.GeoDataFrame:
    colunas = ["osm_uid", "name", "tag_principal", "motivo", "area_m2", "geometry"]
    if not registros:
        return gpd.GeoDataFrame(columns=colunas, geometry="geometry", crs=crs)
    return gpd.GeoDataFrame(registros, geometry="geometry", crs=crs)


def _criar_nos(registros: list[dict], crs: str | None = config.CRS_METRICO) -> gpd.GeoDataFrame:
    colunas = ["osm_uid", "name", "tags_relevantes", "motivo", "geometry"]
    if not registros:
        return gpd.GeoDataFrame(columns=colunas, geometry="geometry", crs=crs)
    return gpd.GeoDataFrame(registros, geometry="geometry", crs=crs)


def _criar_setores(registros: list[dict], crs: str | None = config.CRS_METRICO) -> gpd.GeoDataFrame:
    if not registros:
        cols = [
            "CD_SETOR",
            "NM_BAIRRO",
            "pop_total",
            "dist_min_m",
            "sem_moradores",
            "x_ponto",
            "y_ponto",
            "geometry",
        ]
        return gpd.GeoDataFrame(columns=cols, geometry="geometry", crs=crs)
    df = pd.DataFrame(registros)
    if "geometry" not in df.columns:
        df["geometry"] = [
            box(x - 5.0, y - 5.0, x + 5.0, y + 5.0)
            for x, y in zip(df["x_ponto"], df["y_ponto"], strict=True)
        ]
    return gpd.GeoDataFrame(df, geometry="geometry", crs=crs)


def test_unir_candidatos_preserva_linhas_e_gera_ids_unicos() -> None:
    descartados = _criar_descartados(
        [
            {
                "osm_uid": "way/1",
                "name": "Jardim A",
                "tag_principal": "leisure=garden",
                "motivo": "tag_fora_conjunto",
                "area_m2": 1200.0,
                "geometry": box(0, 0, 30, 40),
            },
            {
                "osm_uid": None,
                "name": None,
                "tag_principal": "place=square",
                "motivo": "area_menor_500",
                "area_m2": 200.0,
                "geometry": box(50, 0, 70, 10),
            },
        ]
    )
    nos = _criar_nos(
        [
            {
                "osm_uid": "way/1",
                "name": "Praça B",
                "tags_relevantes": "leisure=park",
                "motivo": "sem_poligono",
                "geometry": Point(100.0, 100.0),
            },
            {
                "osm_uid": "node/2",
                "name": None,
                "tags_relevantes": "place=square",
                "motivo": "sem_poligono",
                "geometry": Point(200.0, 200.0),
            },
        ]
    )

    unidos = diagnostico.unir_candidatos_excluidos(descartados, nos)

    assert len(unidos) == 4
    assert unidos.crs.to_string() == config.CRS_METRICO
    assert unidos["id_candidato"].is_unique
    assert list(unidos["origem_candidato"]) == [
        diagnostico.ORIGEM_POLIGONO_DESCARTADO,
        diagnostico.ORIGEM_POLIGONO_DESCARTADO,
        diagnostico.ORIGEM_NO_SEM_POLIGONO,
        diagnostico.ORIGEM_NO_SEM_POLIGONO,
    ]
    assert unidos["area_m2"].iloc[:2].tolist() == [1200.0, 200.0]
    assert unidos["area_m2"].iloc[2:].isna().all()
    assert unidos["tag_principal"].iloc[2] == "leisure=park"
    assert unidos["motivo"].iloc[0] == "tag_fora_conjunto"


def test_crs_errado_levanta_erro() -> None:
    desc_wgs = _criar_descartados(
        [
            {
                "osm_uid": "way/1",
                "name": "X",
                "tag_principal": "place=square",
                "motivo": "area",
                "area_m2": 100.0,
                "geometry": box(0, 0, 10, 10),
            }
        ],
        crs=config.CRS_WEB,
    )
    nos_ok = _criar_nos([])
    with pytest.raises(ValueError):
        diagnostico.unir_candidatos_excluidos(desc_wgs, nos_ok)

    setores_sem_crs = _criar_setores(
        [
            {
                "CD_SETOR": "1",
                "NM_BAIRRO": "Centro",
                "pop_total": 100,
                "dist_min_m": 500.0,
                "sem_moradores": False,
                "x_ponto": 0.0,
                "y_ponto": 0.0,
            }
        ],
        crs=None,
    )
    cands_ok = diagnostico.unir_candidatos_excluidos(_criar_descartados([]), _criar_nos([]))
    with pytest.raises(ValueError):
        diagnostico.candidato_excluido_mais_proximo_por_setor(setores_sem_crs, cands_ok)
    with pytest.raises(ValueError):
        diagnostico.diagnostico_extremos(setores_sem_crs, cands_ok)


def test_coluna_ausente_levanta_erro() -> None:
    desc_sem_motivo = _criar_descartados(
        [
            {
                "osm_uid": "way/1",
                "name": "X",
                "tag_principal": "place=square",
                "motivo": "m",
                "area_m2": 100.0,
                "geometry": box(0, 0, 10, 10),
            }
        ]
    ).drop(columns=["motivo"])
    with pytest.raises(KeyError):
        diagnostico.unir_candidatos_excluidos(desc_sem_motivo, _criar_nos([]))

    nos_sem_tag = _criar_nos(
        [
            {
                "osm_uid": "node/1",
                "name": "Y",
                "tags_relevantes": "place=square",
                "motivo": "m",
                "geometry": Point(0, 0),
            }
        ]
    ).drop(columns=["tags_relevantes"])
    with pytest.raises(KeyError):
        diagnostico.unir_candidatos_excluidos(_criar_descartados([]), nos_sem_tag)

    setores_sem_x = _criar_setores(
        [
            {
                "CD_SETOR": "1",
                "NM_BAIRRO": "Centro",
                "pop_total": 10,
                "dist_min_m": 100.0,
                "sem_moradores": False,
                "x_ponto": 0.0,
                "y_ponto": 0.0,
            }
        ]
    ).drop(columns=["x_ponto"])
    cands_vazio = diagnostico.unir_candidatos_excluidos(_criar_descartados([]), _criar_nos([]))
    with pytest.raises(KeyError):
        diagnostico.candidato_excluido_mais_proximo_por_setor(setores_sem_x, cands_vazio)

    with pytest.raises(KeyError):
        diagnostico.selecionar_bairros_extremos(pd.DataFrame({"NM_BAIRRO": ["A"]}))


def test_selecionar_bairros_extremos_limiar_exato_abaixo_e_nan() -> None:
    tabela = pd.DataFrame(
        {
            "NM_BAIRRO": ["Abaixo", "Exato", "SemDado", "Alto"],
            "n_setores": [2, 3, 1, 4],
            "pop_base": [100, 200, 0, 300],
            "pop_acima_800": [49, 100, 0, 240],
            "pct_acima_800": [49.99, 50.0, np.nan, 80.0],
        }
    )

    sel = diagnostico.selecionar_bairros_extremos(tabela, limiar_pct=50.0)

    assert sel["NM_BAIRRO"].tolist() == ["Exato", "Alto"]
    assert list(sel.columns) == list(tabela.columns)


def test_distancia_candidato_ate_borda_poligono_e_no() -> None:
    descartados = _criar_descartados(
        [
            {
                "osm_uid": "p1",
                "name": "Quadra",
                "tag_principal": "leisure=garden",
                "motivo": "tag",
                "area_m2": 100.0,
                "geometry": box(0.0, 0.0, 10.0, 10.0),
            }
        ]
    )
    nos = _criar_nos(
        [
            {
                "osm_uid": "n1",
                "name": "Ponto",
                "tags_relevantes": "place=square",
                "motivo": "no",
                "geometry": Point(1000.0, 1000.0),
            }
        ]
    )
    candidatos = diagnostico.unir_candidatos_excluidos(descartados, nos)
    setores = _criar_setores(
        [
            {
                "CD_SETOR": "fora_pol",
                "NM_BAIRRO": "B1",
                "pop_total": 10,
                "dist_min_m": 200.0,
                "sem_moradores": False,
                "x_ponto": 110.0,
                "y_ponto": 5.0,
            },
            {
                "CD_SETOR": "dentro_pol",
                "NM_BAIRRO": "B1",
                "pop_total": 10,
                "dist_min_m": 200.0,
                "sem_moradores": False,
                "x_ponto": 5.0,
                "y_ponto": 5.0,
            },
            {
                "CD_SETOR": "perto_no",
                "NM_BAIRRO": "B2",
                "pop_total": 10,
                "dist_min_m": 200.0,
                "sem_moradores": False,
                "x_ponto": 1000.0,
                "y_ponto": 1030.0,
            },
        ]
    )

    prox = diagnostico.candidato_excluido_mais_proximo_por_setor(setores, candidatos)

    assert prox["dist_candidato_m"].tolist() == pytest.approx([100.0, 0.0, 30.0])
    assert prox["id_candidato"].tolist() == ["p1", "p1", "n1"]


def test_desempate_maior_area_menor_id_e_poligono_vence_no() -> None:
    descartados = _criar_descartados(
        [
            {
                "osm_uid": "a_menor",
                "name": "P1",
                "tag_principal": "leisure=garden",
                "motivo": "tag",
                "area_m2": 100.0,
                "geometry": box(0.0, 0.0, 10.0, 10.0),
            },
            {
                "osm_uid": "b_maior",
                "name": "P2",
                "tag_principal": "leisure=garden",
                "motivo": "tag",
                "area_m2": 400.0,
                "geometry": box(110.0, 0.0, 130.0, 20.0),
            },
            {
                "osm_uid": "p_id_2",
                "name": "P3",
                "tag_principal": "place=square",
                "motivo": "area",
                "area_m2": 100.0,
                "geometry": box(1000.0, 0.0, 1010.0, 10.0),
            },
            {
                "osm_uid": "p_id_1",
                "name": "P4",
                "tag_principal": "place=square",
                "motivo": "area",
                "area_m2": 100.0,
                "geometry": box(1110.0, 0.0, 1120.0, 10.0),
            },
            {
                "osm_uid": "z_poligono",
                "name": "P5",
                "tag_principal": "place=square",
                "motivo": "area",
                "area_m2": 25.0,
                "geometry": Polygon([(2000, 0), (2005, 0), (2005, 5), (2000, 5)]),
            },
        ]
    )
    nos = _criar_nos(
        [
            {
                "osm_uid": "a_no",
                "name": "N1",
                "tags_relevantes": "place=square",
                "motivo": "no",
                "geometry": Point(2105.0, 2.5),
            },
            {
                "osm_uid": "n_b",
                "name": "N2",
                "tags_relevantes": "place=square",
                "motivo": "no",
                "geometry": Point(3000.0, 0.0),
            },
            {
                "osm_uid": "n_a",
                "name": "N3",
                "tags_relevantes": "place=square",
                "motivo": "no",
                "geometry": Point(3100.0, 0.0),
            },
        ]
    )
    candidatos = diagnostico.unir_candidatos_excluidos(descartados, nos)
    setores = _criar_setores(
        [
            {
                "CD_SETOR": "empate_area",
                "NM_BAIRRO": "B",
                "pop_total": 10,
                "dist_min_m": 100.0,
                "sem_moradores": False,
                "x_ponto": 60.0,
                "y_ponto": 5.0,
            },
            {
                "CD_SETOR": "empate_id_pol",
                "NM_BAIRRO": "B",
                "pop_total": 10,
                "dist_min_m": 100.0,
                "sem_moradores": False,
                "x_ponto": 1060.0,
                "y_ponto": 5.0,
            },
            {
                "CD_SETOR": "pol_vs_no",
                "NM_BAIRRO": "B",
                "pop_total": 10,
                "dist_min_m": 100.0,
                "sem_moradores": False,
                "x_ponto": 2055.0,
                "y_ponto": 2.5,
            },
            {
                "CD_SETOR": "empate_nos",
                "NM_BAIRRO": "B",
                "pop_total": 10,
                "dist_min_m": 100.0,
                "sem_moradores": False,
                "x_ponto": 3050.0,
                "y_ponto": 0.0,
            },
        ]
    )

    prox = diagnostico.candidato_excluido_mais_proximo_por_setor(setores, candidatos)

    assert prox["dist_candidato_m"].tolist() == pytest.approx([50.0, 50.0, 50.0, 50.0])
    assert prox["id_candidato"].tolist() == ["b_maior", "p_id_1", "z_poligono", "n_a"]


def test_sem_candidatos_devolve_nan_e_passa_verificacao() -> None:
    candidatos = diagnostico.unir_candidatos_excluidos(_criar_descartados([]), _criar_nos([]))
    setores = _criar_setores(
        [
            {
                "CD_SETOR": "S1",
                "NM_BAIRRO": "B1",
                "pop_total": 100,
                "dist_min_m": 900.0,
                "sem_moradores": False,
                "x_ponto": 10.0,
                "y_ponto": 10.0,
            }
        ]
    )

    prox = diagnostico.candidato_excluido_mais_proximo_por_setor(setores, candidatos)
    assert prox["dist_candidato_m"].isna().all()
    assert prox["id_candidato"].isna().all()
    assert prox["area_candidato_m2"].isna().all()

    tb_bairros, tb_setores = diagnostico.diagnostico_extremos(
        setores, candidatos, limiar_pct=50.0, n_setores=1
    )
    assert tb_bairros["dist_candidato_m"].isna().all()
    assert tb_bairros["pop_acima_800_ate_800_candidato"].tolist() == [0]
    assert tb_setores["variacao_dist_m"].isna().all()
    diagnostico.verificar_diagnostico(
        setores,
        candidatos,
        tb_bairros,
        tb_setores,
        limiar_pct=50.0,
        n_setores=1,
        dist_por_setor=prox,
    )


def test_sobreposicao_800_exato_e_exclusao_sem_moradores() -> None:
    descartados = _criar_descartados(
        [
            {
                "osm_uid": "c1",
                "name": "Jardim",
                "tag_principal": "leisure=garden",
                "motivo": "tag",
                "area_m2": 100.0,
                "geometry": box(0.0, 0.0, 10.0, 10.0),
            }
        ]
    )
    candidatos = diagnostico.unir_candidatos_excluidos(descartados, _criar_nos([]))
    setores = _criar_setores(
        [
            {
                "CD_SETOR": "S_800_EXATO",
                "NM_BAIRRO": "Extremo",
                "pop_total": 100,
                "dist_min_m": 900.0,
                "sem_moradores": False,
                "x_ponto": 810.0,
                "y_ponto": 5.0,
            },
            {
                "CD_SETOR": "S_800_1",
                "NM_BAIRRO": "Extremo",
                "pop_total": 200,
                "dist_min_m": 950.0,
                "sem_moradores": False,
                "x_ponto": 810.1,
                "y_ponto": 5.0,
            },
            {
                "CD_SETOR": "S_PERTO",
                "NM_BAIRRO": "Extremo",
                "pop_total": 50,
                "dist_min_m": 500.0,
                "sem_moradores": False,
                "x_ponto": 50.0,
                "y_ponto": 5.0,
            },
            {
                "CD_SETOR": "S_VAZIO",
                "NM_BAIRRO": "Extremo",
                "pop_total": 0,
                "dist_min_m": 5000.0,
                "sem_moradores": True,
                "x_ponto": 10.0,
                "y_ponto": 5.0,
            },
        ]
    )

    tb_bairros, tb_setores = diagnostico.diagnostico_extremos(
        setores, candidatos, limiar_pct=50.0, n_setores=10
    )

    assert len(tb_bairros) == 1
    linha = tb_bairros.iloc[0]
    assert linha["pop_base"] == 350
    assert linha["n_setores"] == 3
    assert linha["pop_acima_800"] == 300
    assert linha["dist_max_m"] == pytest.approx(950.0)
    assert linha["dist_candidato_m"] == pytest.approx(40.0)
    assert linha["pop_acima_800_ate_800_candidato"] == 100
    assert linha["n_setores_acima_800_ate_800_candidato"] == 1
    assert "S_VAZIO" not in tb_setores["CD_SETOR"].tolist()
    diagnostico.verificar_diagnostico(
        setores, candidatos, tb_bairros, tb_setores, limiar_pct=50.0, n_setores=10
    )


def test_top_n_ordem_desempate_e_variacao_positiva() -> None:
    descartados = _criar_descartados(
        [
            {
                "osm_uid": "c1",
                "name": "Area",
                "tag_principal": "leisure=garden",
                "motivo": "tag",
                "area_m2": 100.0,
                "geometry": box(0.0, 0.0, 10.0, 10.0),
            }
        ]
    )
    candidatos = diagnostico.unir_candidatos_excluidos(descartados, _criar_nos([]))
    setores = _criar_setores(
        [
            {
                "CD_SETOR": "S_SEM_MOR",
                "NM_BAIRRO": "B1",
                "pop_total": 0,
                "dist_min_m": 9999.0,
                "sem_moradores": True,
                "x_ponto": 10.0,
                "y_ponto": 5.0,
            },
            {
                "CD_SETOR": "S_EMP_POP_MENOR",
                "NM_BAIRRO": "B1",
                "pop_total": 80,
                "dist_min_m": 1200.0,
                "sem_moradores": False,
                "x_ponto": 310.0,
                "y_ponto": 5.0,
            },
            {
                "CD_SETOR": "S_EMP_POP_MAIOR",
                "NM_BAIRRO": "B1",
                "pop_total": 150,
                "dist_min_m": 1200.0,
                "sem_moradores": False,
                "x_ponto": 210.0,
                "y_ponto": 5.0,
            },
            {
                "CD_SETOR": "S_COD_B",
                "NM_BAIRRO": "B2",
                "pop_total": 50,
                "dist_min_m": 1000.0,
                "sem_moradores": False,
                "x_ponto": 1510.0,
                "y_ponto": 5.0,
            },
            {
                "CD_SETOR": "S_COD_A",
                "NM_BAIRRO": "B2",
                "pop_total": 50,
                "dist_min_m": 1000.0,
                "sem_moradores": False,
                "x_ponto": 510.0,
                "y_ponto": 5.0,
            },
        ]
    )

    tb_bairros, tb_setores = diagnostico.diagnostico_extremos(
        setores, candidatos, limiar_pct=50.0, n_setores=3
    )

    assert tb_setores["CD_SETOR"].tolist() == [
        "S_EMP_POP_MAIOR",
        "S_EMP_POP_MENOR",
        "S_COD_A",
    ]
    assert tb_setores["variacao_dist_m"].tolist() == pytest.approx([1000.0, 900.0, 500.0])
    diagnostico.verificar_diagnostico(
        setores, candidatos, tb_bairros, tb_setores, limiar_pct=50.0, n_setores=3
    )


def test_verificar_diagnostico_rejeita_adulteracoes() -> None:
    descartados = _criar_descartados(
        [
            {
                "osm_uid": "c1",
                "name": "Jardim",
                "tag_principal": "leisure=garden",
                "motivo": "tag",
                "area_m2": 100.0,
                "geometry": box(0.0, 0.0, 10.0, 10.0),
            }
        ]
    )
    candidatos = diagnostico.unir_candidatos_excluidos(descartados, _criar_nos([]))
    setores = _criar_setores(
        [
            {
                "CD_SETOR": "S1",
                "NM_BAIRRO": "B1",
                "pop_total": 100,
                "dist_min_m": 900.0,
                "sem_moradores": False,
                "x_ponto": 110.0,
                "y_ponto": 5.0,
            }
        ]
    )
    prox = diagnostico.candidato_excluido_mais_proximo_por_setor(setores, candidatos)
    tb_bairros, tb_setores = diagnostico.diagnostico_extremos(
        setores, candidatos, limiar_pct=50.0, n_setores=1
    )

    adul_set = tb_setores.copy()
    adul_set.loc[0, "dist_candidato_m"] = 99.0
    with pytest.raises(AssertionError):
        diagnostico.verificar_diagnostico(
            setores, candidatos, tb_bairros, adul_set, limiar_pct=50.0, n_setores=1
        )

    adul_bai = tb_bairros.copy()
    adul_bai.loc[0, "dist_candidato_m"] = 99.0
    with pytest.raises(AssertionError):
        diagnostico.verificar_diagnostico(
            setores, candidatos, adul_bai, tb_setores, limiar_pct=50.0, n_setores=1
        )

    adul_prox = prox.copy()
    adul_prox.loc[0, "dist_candidato_m"] = 99.0
    with pytest.raises(AssertionError):
        diagnostico.verificar_diagnostico(
            setores,
            candidatos,
            tb_bairros,
            tb_setores,
            limiar_pct=50.0,
            n_setores=1,
            dist_por_setor=adul_prox,
        )

    adul_pop = tb_bairros.copy()
    adul_pop.loc[0, "pop_acima_800_ate_800_candidato"] = 101
    with pytest.raises(AssertionError):
        diagnostico.verificar_diagnostico(
            setores, candidatos, adul_pop, tb_setores, limiar_pct=50.0, n_setores=1
        )

    with pytest.raises(AssertionError):
        diagnostico.verificar_diagnostico(
            setores,
            candidatos,
            tb_bairros.iloc[0:0],
            tb_setores,
            limiar_pct=50.0,
            n_setores=1,
        )


def test_verificar_diagnostico_rejeita_tag_e_motivo_candidato_adulterados() -> None:
    descartados = _criar_descartados(
        [
            {
                "osm_uid": "c1",
                "name": "Jardim",
                "tag_principal": "leisure=garden",
                "motivo": "tag",
                "area_m2": 100.0,
                "geometry": box(0.0, 0.0, 10.0, 10.0),
            }
        ]
    )
    candidatos = diagnostico.unir_candidatos_excluidos(descartados, _criar_nos([]))
    setores = _criar_setores(
        [
            {
                "CD_SETOR": "S1",
                "NM_BAIRRO": "B1",
                "pop_total": 100,
                "dist_min_m": 900.0,
                "sem_moradores": False,
                "x_ponto": 110.0,
                "y_ponto": 5.0,
            }
        ]
    )
    tb_bairros, tb_setores = diagnostico.diagnostico_extremos(setores, candidatos, n_setores=1)
    assert tb_setores.loc[0, "dist_candidato_m"] == pytest.approx(100.0)

    adul_tag = tb_setores.copy()
    adul_tag.loc[0, "tag_candidato"] = "place=square"
    with pytest.raises(AssertionError):
        diagnostico.verificar_diagnostico(setores, candidatos, tb_bairros, adul_tag, n_setores=1)

    adul_motivo = tb_setores.copy()
    adul_motivo.loc[0, "motivo_candidato"] = "area_menor"
    with pytest.raises(AssertionError):
        diagnostico.verificar_diagnostico(
            setores, candidatos, tb_bairros, adul_motivo, n_setores=1
        )


def test_verificar_diagnostico_rejeita_id_candidato_trocado_no_bairro() -> None:
    descartados = _criar_descartados(
        [
            {
                "osm_uid": "c1",
                "name": "Jardim Um",
                "tag_principal": "leisure=garden",
                "motivo": "tag",
                "area_m2": 100.0,
                "geometry": box(0.0, 0.0, 10.0, 10.0),
            },
            {
                "osm_uid": "c2",
                "name": "Jardim Dois",
                "tag_principal": "leisure=garden",
                "motivo": "tag",
                "area_m2": 200.0,
                "geometry": box(200.0, 0.0, 210.0, 10.0),
            },
        ]
    )
    candidatos = diagnostico.unir_candidatos_excluidos(descartados, _criar_nos([]))
    setores = _criar_setores(
        [
            {
                "CD_SETOR": "S1",
                "NM_BAIRRO": "B1",
                "pop_total": 100,
                "dist_min_m": 900.0,
                "sem_moradores": False,
                "x_ponto": 60.0,
                "y_ponto": 5.0,
            }
        ]
    )
    tb_bairros, tb_setores = diagnostico.diagnostico_extremos(setores, candidatos, n_setores=1)
    assert tb_bairros.loc[0, "dist_candidato_m"] == pytest.approx(50.0)
    assert tb_bairros.loc[0, "id_candidato"] == "c1"

    adul_bai = tb_bairros.copy()
    adul_bai.loc[0, "id_candidato"] = "c2"
    with pytest.raises(AssertionError):
        diagnostico.verificar_diagnostico(setores, candidatos, adul_bai, tb_setores, n_setores=1)


def test_verificar_diagnostico_rejeita_id_candidato_inexistente_no_setor() -> None:
    descartados = _criar_descartados(
        [
            {
                "osm_uid": "c1",
                "name": "Jardim",
                "tag_principal": "leisure=garden",
                "motivo": "tag",
                "area_m2": 100.0,
                "geometry": box(0.0, 0.0, 10.0, 10.0),
            }
        ]
    )
    candidatos = diagnostico.unir_candidatos_excluidos(descartados, _criar_nos([]))
    setores = _criar_setores(
        [
            {
                "CD_SETOR": "S1",
                "NM_BAIRRO": "B1",
                "pop_total": 100,
                "dist_min_m": 900.0,
                "sem_moradores": False,
                "x_ponto": 110.0,
                "y_ponto": 5.0,
            }
        ]
    )
    tb_bairros, tb_setores = diagnostico.diagnostico_extremos(setores, candidatos, n_setores=1)

    adul_set = tb_setores.copy()
    adul_set.loc[0, "id_candidato"] = "inexistente"
    with pytest.raises(AssertionError):
        diagnostico.verificar_diagnostico(setores, candidatos, tb_bairros, adul_set, n_setores=1)


def test_verificar_diagnostico_valida_e_rejeita_desempate_por_area() -> None:
    descartados = _criar_descartados(
        [
            {
                "osm_uid": "c_menor",
                "name": "Menor",
                "tag_principal": "leisure=garden",
                "motivo": "tag",
                "area_m2": 100.0,
                "geometry": box(0.0, 0.0, 10.0, 10.0),
            },
            {
                "osm_uid": "c_maior",
                "name": "Maior",
                "tag_principal": "leisure=nature_reserve",
                "motivo": "tag",
                "area_m2": 200.0,
                "geometry": box(210.0, 0.0, 230.0, 10.0),
            },
        ]
    )
    candidatos = diagnostico.unir_candidatos_excluidos(descartados, _criar_nos([]))
    setores = _criar_setores(
        [
            {
                "CD_SETOR": "S1",
                "NM_BAIRRO": "B1",
                "pop_total": 100,
                "dist_min_m": 900.0,
                "sem_moradores": False,
                "x_ponto": 110.0,
                "y_ponto": 5.0,
            }
        ]
    )
    tb_bairros, tb_setores = diagnostico.diagnostico_extremos(setores, candidatos, n_setores=1)
    assert tb_setores.loc[0, "dist_candidato_m"] == pytest.approx(100.0)
    assert tb_setores.loc[0, "id_candidato"] == "c_maior"
    assert tb_bairros.loc[0, "dist_candidato_m"] == pytest.approx(100.0)
    assert tb_bairros.loc[0, "id_candidato"] == "c_maior"

    diagnostico.verificar_diagnostico(setores, candidatos, tb_bairros, tb_setores, n_setores=1)

    adul_set = tb_setores.copy()
    adul_set.loc[0, "id_candidato"] = "c_menor"
    adul_set.loc[0, "nome_candidato"] = "Menor"
    adul_set.loc[0, "tag_candidato"] = "leisure=garden"
    adul_set.loc[0, "area_candidato_m2"] = 100.0
    with pytest.raises(AssertionError):
        diagnostico.verificar_diagnostico(setores, candidatos, tb_bairros, adul_set, n_setores=1)

    adul_bai = tb_bairros.copy()
    adul_bai.loc[0, "id_candidato"] = "c_menor"
    adul_bai.loc[0, "nome_candidato"] = "Menor"
    adul_bai.loc[0, "tag_candidato"] = "leisure=garden"
    adul_bai.loc[0, "area_candidato_m2"] = 100.0
    with pytest.raises(AssertionError):
        diagnostico.verificar_diagnostico(setores, candidatos, adul_bai, tb_setores, n_setores=1)


def test_dados_reais_diagnostico_extremos() -> None:
    caminho_setores = config.PROCESSED_DIR / "setores_proximidade_31985.gpkg"
    caminho_descartados = config.INTERIM_DIR / "espacos_descartados_31985.gpkg"
    caminho_nos = config.INTERIM_DIR / "candidatos_nao_poligonais_31985.gpkg"
    if not (caminho_setores.exists() and caminho_descartados.exists() and caminho_nos.exists()):
        pytest.skip("Camadas reais de proximidade ou candidatos excluídos ausentes.")

    setores = gpd.read_file(caminho_setores)
    descartados = gpd.read_file(caminho_descartados)
    nos = gpd.read_file(caminho_nos, layer="nos")

    candidatos = diagnostico.unir_candidatos_excluidos(descartados, nos)
    assert len(candidatos) == len(descartados) + len(nos)
    assert candidatos["id_candidato"].is_unique

    prox = diagnostico.candidato_excluido_mais_proximo_por_setor(setores, candidatos)
    tb_bairros, tb_setores = diagnostico.diagnostico_extremos(setores, candidatos)

    diagnostico.verificar_diagnostico(
        setores,
        candidatos,
        tb_bairros,
        tb_setores,
        dist_por_setor=prox,
    )

    bairros_todos = indicadores.tabela_indicadores_bairros(setores)
    assert len(tb_bairros) == int(
        (bairros_todos["pct_acima_800"] >= config.LIMIAR_BAIRRO_EXTREMO_PCT).sum()
    )

    geoms_brutas = [*descartados.geometry.tolist(), *nos.geometry.tolist()]
    mapa_xy = {
        row["CD_SETOR"]: (float(row["x_ponto"]), float(row["y_ponto"]))
        for _, row in setores.iterrows()
    }
    for _, linha in tb_setores.iterrows():
        x, y = mapa_xy[linha["CD_SETOR"]]
        ponto = Point(x, y)
        dist_bruta = min(float(ponto.distance(geom)) for geom in geoms_brutas)
        assert float(linha["dist_candidato_m"]) == pytest.approx(dist_bruta, abs=1e-9)
