"""Testes sintéticos de classificação, geometria, associação e score de equipamentos."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point, Polygon, box

from greenaccess_jp import config, dataset, equipamentos


def test_montar_query_equipamentos_overpass() -> None:
    query = dataset.montar_query_equipamentos_overpass(
        bbox=(-7.25, -34.95, -7.05, -34.78),
        snapshot="2026-11-03T00:00:00Z",
    )
    assert query == (
        '[out:json][timeout:300][date:"2026-11-03T00:00:00Z"];\n'
        "(\n"
        '  nwr["leisure"~"^(playground|pitch|fitness_station)$"](-7.25,-34.95,-7.05,-34.78);\n'
        '  nwr["amenity"="bench"](-7.25,-34.95,-7.05,-34.78);\n'
        '  nwr["lit"="yes"][!"highway"](-7.25,-34.95,-7.05,-34.78);\n'
        ");\n"
        "out geom;\n"
    )


def test_classificacao_categorias_e_via_lit_com_highway() -> None:
    assert equipamentos.classificar_categorias_equipamento({"leisure": "playground"}) == [
        "infantil"
    ]
    assert equipamentos.classificar_categorias_equipamento({"leisure": "pitch"}) == ["esporte"]
    assert equipamentos.classificar_categorias_equipamento({"leisure": "fitness_station"}) == [
        "esporte"
    ]
    assert equipamentos.classificar_categorias_equipamento({"amenity": "bench"}) == [
        "permanencia"
    ]
    assert equipamentos.classificar_categorias_equipamento({"lit": "yes"}) == ["iluminacao"]
    assert (
        equipamentos.classificar_categorias_equipamento(
            {"lit": "yes", "highway": "residential"}
        )
        == []
    )
    assert equipamentos.classificar_categorias_equipamento(
        {"leisure": "pitch", "lit": "yes"}
    ) == ["esporte", "iluminacao"]
    assert equipamentos.classificar_categorias_equipamento(
        {"leisure": "pitch", "lit": "yes", "highway": "pedestrian"}
    ) == ["esporte"]


def test_leitura_json_overpass_geometrias_deduplicacao_e_invalidas(tmp_path: Path) -> None:
    payload = {
        "elements": [
            {
                "type": "node",
                "id": 10,
                "lat": -7.1200,
                "lon": -34.8600,
                "tags": {"amenity": "bench", "name": "Banco Norte"},
            },
            {
                "type": "node",
                "id": 10,
                "lat": -7.1200,
                "lon": -34.8600,
                "tags": {"amenity": "bench", "name": "Banco Norte"},
            },
            {
                "type": "way",
                "id": 20,
                "tags": {"leisure": "playground"},
                "geometry": [
                    {"lat": -7.1200, "lon": -34.8600},
                    {"lat": -7.1200, "lon": -34.8598},
                    {"lat": -7.1198, "lon": -34.8598},
                    {"lat": -7.1198, "lon": -34.8600},
                    {"lat": -7.1200, "lon": -34.8600},
                ],
            },
            {
                "type": "way",
                "id": 30,
                "tags": {"amenity": "bench"},
                "geometry": [
                    {"lat": -7.1210, "lon": -34.8610},
                    {"lat": -7.1210, "lon": -34.8608},
                ],
            },
            {
                "type": "way",
                "id": 31,
                "tags": {"amenity": "bench"},
                "geometry": [
                    {"lat": -7.1212, "lon": -34.8612},
                    {"lat": -7.1212, "lon": -34.8610},
                    {"lat": -7.1210, "lon": -34.8610},
                    {"lat": -7.1212, "lon": -34.8612},
                ],
            },
            {
                "type": "way",
                "id": 32,
                "tags": {"lit": "yes", "highway": "footway"},
                "geometry": [
                    {"lat": -7.1215, "lon": -34.8615},
                    {"lat": -7.1215, "lon": -34.8612},
                ],
            },
            {
                "type": "relation",
                "id": 40,
                "tags": {"type": "multipolygon", "leisure": "pitch", "lit": "yes"},
                "members": [
                    {
                        "type": "way",
                        "ref": 401,
                        "role": "outer",
                        "geometry": [
                            {"lat": -7.1220, "lon": -34.8620},
                            {"lat": -7.1220, "lon": -34.8617},
                            {"lat": -7.1217, "lon": -34.8617},
                            {"lat": -7.1217, "lon": -34.8620},
                            {"lat": -7.1220, "lon": -34.8620},
                        ],
                    }
                ],
            },
            {
                "type": "way",
                "id": 50,
                "tags": {"leisure": "playground"},
                "geometry": [{"lat": -7.1230, "lon": -34.8630}],
            },
            {
                "type": "node",
                "id": 60,
                "tags": {"lit": "yes"},
            },
        ]
    }
    caminho = tmp_path / "equipamentos_overpass.json"
    caminho.write_text(json.dumps(payload), encoding="utf-8")

    df_el, gdf_eq = equipamentos.extrair_equipamentos_osm(caminho)

    assert gdf_eq.crs is not None
    assert gdf_eq.crs.to_string() == "EPSG:31985"
    assert len(df_el) == 7
    assert len(gdf_eq) == 5
    assert list(gdf_eq["osm_uid"]) == [
        "node/10",
        "way/20",
        "way/30",
        "way/31",
        "relation/40",
    ]

    geoms_por_uid = dict(zip(gdf_eq["osm_uid"], gdf_eq.geometry, strict=True))
    assert isinstance(geoms_por_uid["node/10"], Point)
    assert isinstance(geoms_por_uid["way/20"], Polygon)
    assert isinstance(geoms_por_uid["way/30"], LineString)
    assert isinstance(geoms_por_uid["way/31"], LineString)
    assert isinstance(geoms_por_uid["relation/40"], Polygon)

    espacos = gpd.GeoDataFrame(
        {"id_espaco": [1], "porte": ["Local"], "area_m2": [1000.0]},
        geometry=[geoms_por_uid["way/20"].buffer(5.0)],
        crs=config.CRS_METRICO,
    )
    espacos_out, _, funil = equipamentos.associar_equipamentos_espacos(
        espacos=espacos,
        equipamentos=gdf_eq,
        df_elementos=df_el,
    )
    funil_idx = funil.set_index("categoria")
    assert int(funil_idx.loc["infantil", "n_baixados"]) == 2
    assert int(funil_idx.loc["infantil", "n_geometria_invalida"]) == 1
    assert int(funil_idx.loc["infantil", "n_geometria_valida"]) == 1
    assert int(funil_idx.loc["permanencia", "n_baixados"]) == 3
    assert int(funil_idx.loc["esporte", "n_baixados"]) == 1
    assert int(funil_idx.loc["iluminacao", "n_baixados"]) == 2
    assert int(funil_idx.loc["iluminacao", "n_geometria_invalida"]) == 1
    assert int(funil_idx.loc["iluminacao", "n_geometria_valida"]) == 1
    equipamentos.verificar_equipamentos(espacos_out, funil)


def test_borda_15_0_m_e_15_1_m_e_iluminacao_sem_faixa() -> None:
    espacos = gpd.GeoDataFrame(
        {
            "id_espaco": [1, 2],
            "porte": ["Parque", "Local"],
            "area_m2": [10000.0, 1000.0],
        },
        geometry=[
            box(0.0, 0.0, 100.0, 100.0),
            box(500.0, 0.0, 540.0, 25.0),
        ],
        crs=config.CRS_METRICO,
    )
    gdf_eq = gpd.GeoDataFrame(
        {
            "osm_type": ["node", "node", "node", "node", "node", "node", "way"],
            "osm_id": [1, 2, 3, 4, 5, 6, 7],
            "osm_uid": [
                "node/1",
                "node/2",
                "node/3",
                "node/4",
                "node/5",
                "node/6",
                "way/7",
            ],
            "name": [None] * 7,
            "categorias": [
                ("infantil",),
                ("infantil",),
                ("esporte",),
                ("permanencia",),
                ("iluminacao",),
                ("iluminacao",),
                ("esporte", "iluminacao"),
            ],
        },
        geometry=[
            Point(115.0, 50.0),
            Point(109.0, 112.0),
            Point(115.1, 50.0),
            Point(115.0, 20.0),
            Point(100.1, 50.0),
            Point(540.0, 10.0),
            box(105.0, 10.0, 112.0, 20.0),
        ],
        crs=config.CRS_METRICO,
    )

    saida, _, funil = equipamentos.associar_equipamentos_espacos(espacos, gdf_eq)
    s1 = saida.loc[saida["id_espaco"] == 1].iloc[0]
    s2 = saida.loc[saida["id_espaco"] == 2].iloc[0]

    assert bool(s1["tem_infantil"]) is True
    assert int(s1["n_infantil"]) == 2
    assert bool(s1["tem_esporte"]) is True
    assert int(s1["n_esporte"]) == 1
    assert bool(s1["tem_permanencia"]) is True
    assert int(s1["n_permanencia"]) == 1
    assert bool(s1["tem_iluminacao"]) is False
    assert int(s1["n_iluminacao"]) == 0
    assert int(s1["score_estrutura"]) == 3

    assert bool(s2["tem_iluminacao"]) is True
    assert int(s2["n_iluminacao"]) == 1
    assert int(s2["score_estrutura"]) == 1

    equipamentos.verificar_equipamentos(saida, funil)


def test_pares_multiplos_score_tabelas_e_erros_verificacao() -> None:
    espacos = gpd.GeoDataFrame(
        {
            "id_espaco": [1, 2, 3],
            "porte": ["Local", "de Bairro", "Parque"],
            "area_m2": [1000.0, 4000.0, 12000.0],
        },
        geometry=[
            box(0.0, 0.0, 40.0, 25.0),
            box(60.0, 0.0, 140.0, 50.0),
            box(300.0, 0.0, 420.0, 100.0),
        ],
        crs=config.CRS_METRICO,
    )
    gdf_eq = gpd.GeoDataFrame(
        {
            "osm_type": ["node", "node", "node", "node", "node"],
            "osm_id": [1, 2, 3, 4, 5],
            "osm_uid": ["node/1", "node/2", "node/3", "node/4", "node/5"],
            "name": [None] * 5,
            "categorias": [
                ("permanencia",),
                ("permanencia",),
                ("infantil",),
                ("esporte", "iluminacao"),
                ("permanencia",),
            ],
        },
        geometry=[
            Point(50.0, 10.0),
            Point(310.0, 10.0),
            Point(320.0, 10.0),
            Point(330.0, 10.0),
            Point(900.0, 900.0),
        ],
        crs=config.CRS_METRICO,
    )

    saida, pares, funil = equipamentos.associar_equipamentos_espacos(espacos, gdf_eq)
    assert list(saida["score_estrutura"]) == [1, 1, 4]
    assert len(pares) == 6

    funil_perm = funil.loc[funil["categoria"] == "permanencia"].iloc[0]
    assert int(funil_perm["n_geometria_valida"]) == 3
    assert int(funil_perm["n_assoc_0_espacos"]) == 1
    assert int(funil_perm["n_assoc_1_espaco"]) == 1
    assert int(funil_perm["n_assoc_2_mais_espacos"]) == 1
    assert int(funil_perm["n_associados"]) == 2
    assert int(funil_perm["n_pares_equipamento_espaco"]) == 3

    pres = equipamentos.tabela_presenca_por_porte(saida)
    pres_tot_perm = pres.loc[
        (pres["categoria"] == "permanencia") & (pres["porte"] == "Total")
    ].iloc[0]
    assert int(pres_tot_perm["n_espacos"]) == 3
    assert int(pres_tot_perm["n_com"]) == 3
    assert float(pres_tot_perm["percentual"]) == 100.0

    pres_tot_inf = pres.loc[
        (pres["categoria"] == "infantil") & (pres["porte"] == "Total")
    ].iloc[0]
    assert int(pres_tot_inf["n_com"]) == 1

    dist_score = equipamentos.tabela_score_por_porte(saida)
    tot_scores = dist_score.loc[dist_score["porte"] == "Total"].set_index("score_estrutura")
    assert [int(tot_scores.loc[s, "n_espacos"]) for s in range(5)] == [0, 2, 0, 0, 1]

    equipamentos.verificar_equipamentos(saida, funil)

    saida_ruim = saida.copy()
    saida_ruim.loc[0, "score_estrutura"] = 5
    with pytest.raises(AssertionError):
        equipamentos.verificar_equipamentos(saida_ruim, funil)

    funil_ruim = funil.copy()
    funil_ruim.loc[0, "n_associados"] = 99
    with pytest.raises(AssertionError):
        equipamentos.verificar_equipamentos(saida, funil_ruim)
