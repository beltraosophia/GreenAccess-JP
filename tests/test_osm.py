"""Testes das funções de inventário do OSM: porte, fusão, regra de inclusão e nomes."""

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point, box

from greenaccess_jp import config, osm


def _pre_fusao(linhas: list[dict]) -> gpd.GeoDataFrame:
    base = {
        "access": None,
        "tinha_buraco": False,
        "origem": "tag",
        "regra_inclusao": "tag_padrao",
        "tag_principal": "leisure=park",
    }
    registros = []
    for linha in linhas:
        reg = {**base, **linha}
        reg["area_m2"] = reg["geometry"].area
        registros.append(reg)
    return gpd.GeoDataFrame(registros, geometry="geometry", crs=config.CRS_METRICO)


@pytest.mark.parametrize(
    ("area", "esperado"),
    [
        (500.0, "Local"),
        (2499.9, "Local"),
        (2500.0, "de Bairro"),
        (9999.9, "de Bairro"),
        (10000.0, "Parque"),
        (250000.0, "Parque"),
    ],
)
def test_classificar_porte_limites(area: float, esperado: str) -> None:
    """Limites inferiores inclusivos: 500, 2.500 e 10.000 m²."""
    assert osm.classificar_porte(area) == esperado


def test_classificar_porte_abaixo_do_minimo() -> None:
    """Área abaixo de 500 m² não tem porte."""
    with pytest.raises(ValueError, match="abaixo do mínimo"):
        osm.classificar_porte(499.9)


def test_fundir_poligonos_une_vizinhos_e_mantem_disjuntos() -> None:
    gdf = _pre_fusao(
        [
            {"osm_uid": "way/1", "name": "Praça A", "geometry": box(0, 0, 30, 30)},
            {
                "osm_uid": "way/2",
                "name": "Praça B",
                "geometry": box(30, 0, 80, 30),
                "origem": "regra",
                "regra_inclusao": "nome_praca_tag_alternativa",
            },
            {"osm_uid": "way/3", "name": None, "geometry": box(500, 500, 540, 540)},
        ]
    )
    manchas = osm.fundir_poligonos(gdf)
    assert len(manchas) == 2
    grande = manchas.iloc[0]
    assert grande["id_espaco"] == 1
    assert grande["n_poligonos_origem"] == 2
    assert grande["origem_inclusao"] == "tag+regra"
    assert grande["regra_inclusao"] == "tag_padrao+nome_praca_tag_alternativa"
    assert grande["nome_maior_poligono_nomeado"] == "Praça B"
    assert grande["area_m2"] == pytest.approx(30 * 30 + 50 * 30)
    pequena = manchas.iloc[1]
    assert pequena["origem_inclusao"] == "tag"
    assert pd.isna(pequena["nome_maior_poligono_nomeado"])
    assert not pequena["tinha_buraco"]


def test_fundir_poligonos_propaga_tinha_buraco() -> None:
    """A mancha herda `tinha_buraco` se algum polígono de origem tinha anel interno."""
    gdf = _pre_fusao(
        [
            {
                "osm_uid": "relation/1",
                "name": "A",
                "geometry": box(0, 0, 40, 40),
                "tinha_buraco": True,
            },
            {"osm_uid": "way/2", "name": "B", "geometry": box(40, 0, 60, 40)},
        ]
    )
    assert bool(osm.fundir_poligonos(gdf).iloc[0]["tinha_buraco"])


def test_nome_comeca_com_praca() -> None:
    """Nomes iniciados pela palavra Praça/Praca (e não por palavras derivadas)."""
    assert osm._nome_comeca_com_praca("Praça do Povo")
    assert osm._nome_comeca_com_praca("praca 6 de Junho")
    assert not osm._nome_comeca_com_praca("Pracinha Azul")
    assert not osm._nome_comeca_com_praca(None)


def test_nome_ou_padrao_nunca_nan() -> None:
    """Nome ausente aparece como '(sem nome)', nunca 'nan'."""
    assert osm._nome_ou_padrao(float("nan")) == "(sem nome)"
    assert osm._nome_ou_padrao(None) == "(sem nome)"
    assert osm._nome_ou_padrao("  ") == "(sem nome)"
    assert osm._nome_ou_padrao("Parque X") == "Parque X"


def test_selecionar_regra_alternativa() -> None:
    """Regra: nome com 'Praça', tag landuse=recreation_ground/highway=pedestrian e área ≥ 500."""
    gdf = gpd.GeoDataFrame(
        {
            "name": ["Praça A", "Praça B", "Parque C", "Praça D", "Praça E"],
            "tag_principal": [
                "landuse=recreation_ground",
                "highway=pedestrian",
                "landuse=recreation_ground",
                "tourism=zoo",
                "highway=pedestrian",
            ],
            "area_m2": [600.0, 2000.0, 5000.0, 9000.0, 499.0],
        },
        geometry=[Point(0, 0)] * 5,
        crs=config.CRS_METRICO,
    )
    incluidos, excluidos = osm.selecionar_poligonos_regra_alternativa(gdf)
    assert list(incluidos["name"]) == ["Praça A", "Praça B"]
    assert list(excluidos["name"]) == ["Parque C", "Praça D", "Praça E"]


def test_classificar_leitura_candidato() -> None:
    assert (
        osm.classificar_leitura_candidato({"place": "suburb"})
        == "rótulo de bairro (place=suburb)"
    )
    assert (
        osm.classificar_leitura_candidato({"place": "locality"})
        == "indefinido (place=locality)"
    )
    assert (
        osm.classificar_leitura_candidato({"leisure": "park"})
        == "possível espaço sem polígono"
    )
    assert (
        osm.classificar_leitura_candidato({"highway": "pedestrian"})
        == "possível espaço sem polígono"
    )

