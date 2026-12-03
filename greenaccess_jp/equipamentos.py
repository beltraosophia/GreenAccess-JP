"""Extração de equipamentos no OpenStreetMap, associação espacial às manchas e score."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box

from greenaccess_jp import config, osm

COLUNAS_ELEMENTOS_EQUIPAMENTOS: tuple[str, ...] = (
    "osm_type", "osm_id", "osm_uid", "name", "categorias", "geometria_valida",
)
COLUNAS_EQUIPAMENTOS_GDF: tuple[str, ...] = (
    "osm_type", "osm_id", "osm_uid", "name", "categorias", "geometry",
)
COLUNAS_PARES_ASSOCIACAO: tuple[str, ...] = ("osm_uid", "categoria", "id_espaco", "dist_m")
COLUNAS_FUNIL_EQUIPAMENTOS: tuple[str, ...] = (
    "categoria",
    "n_baixados",
    "n_geometria_invalida",
    "n_geometria_valida",
    "n_assoc_0_espacos",
    "n_assoc_1_espaco",
    "n_assoc_2_mais_espacos",
    "n_associados",
    "n_pares_equipamento_espaco",
)
COLUNAS_PRESENCA_POR_PORTE: tuple[str, ...] = (
    "categoria", "porte", "n_espacos", "n_com", "percentual",
)
COLUNAS_SCORE_POR_PORTE: tuple[str, ...] = (
    "porte", "score_estrutura", "n_espacos_porte", "n_espacos", "percentual",
)


def classificar_categorias_equipamento(tags: Mapping[str, Any]) -> list[str]:
    """Classifica as tags OSM nas categorias de equipamentos (lista ordenada)."""
    categorias: list[str] = []
    chave_excluir = config.OSM_EQUIPAMENTOS_TAG_EXCLUIR_ILUMINACAO
    for cat in config.CATEGORIAS_EQUIPAMENTOS:
        if cat == "iluminacao" and tags.get(chave_excluir) is not None:
            continue
        if any(tags.get(k) == v for k, v in config.OSM_EQUIPAMENTOS_CATEGORIAS[cat]):
            categorias.append(cat)
    return categorias


def _coord_wgs84_valida(lon_raw: Any, lat_raw: Any) -> tuple[float, float] | None:
    if lon_raw is None or lat_raw is None:
        return None
    try:
        lon, lat = float(lon_raw), float(lat_raw)
    except (TypeError, ValueError):
        return None
    if np.isfinite(lon) and np.isfinite(lat) and -180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0:
        return (lon, lat)
    return None


def construir_geometria_equipamento_wgs84(
    elemento: Mapping[str, Any],
) -> Point | LineString | Polygon | MultiPolygon | None:
    """Constrói a geometria em EPSG:4326 (graus) ou retorna None se vazia ou inválida."""
    tipo = elemento.get("type")
    tags = elemento.get("tags") or {}

    if tipo == "node":
        par = _coord_wgs84_valida(elemento.get("lon"), elemento.get("lat"))
        if par is None:
            return None
        ponto = Point(par[0], par[1])
        return ponto if not ponto.is_empty and ponto.is_valid else None

    if tipo == "way":
        coords = [
            par
            for pt in (elemento.get("geometry") or [])
            if (par := _coord_wgs84_valida(pt.get("lon"), pt.get("lat"))) is not None
        ]
        eh_fechada = len(coords) >= 2 and coords[0] == coords[-1]
        if eh_fechada and tags.get("leisure") in config.OSM_EQUIPAMENTOS_LEISURE_POLIGONO:
            poligono, _, _ = osm.construir_poligono_elemento_osm(dict(elemento))
            return poligono
        if len(coords) < 2:
            return None
        linha = LineString(coords)
        return linha if not linha.is_empty and linha.is_valid and float(linha.length) > 0 else None

    if tipo == "relation":
        if tags.get("type") not in (None, "multipolygon"):
            return None
        poligono, _, _ = osm.construir_poligono_elemento_osm(dict(elemento))
        return poligono

    return None


def _geometria_metrica_valida(geom: Any) -> bool:
    if geom is None or geom.is_empty or not geom.is_valid:
        return False
    if isinstance(geom, (Polygon, MultiPolygon)):
        return float(geom.area) > 0.0
    if isinstance(geom, LineString):
        return float(geom.length) > 0.0
    if isinstance(geom, Point):
        return bool(np.isfinite(geom.x) and np.isfinite(geom.y))
    return False


def extrair_equipamentos_osm(
    fonte: Path | str | Mapping[str, Any] = config.RAW_DIR / config.OSM_EQUIPAMENTOS_RAW_FILENAME,
) -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    """Lê elementos Overpass, deduplica por tipo e id e projeta geometrias para EPSG:31985.

    Retorna ``(df_elementos, gdf_equipamentos)`` em metros (EPSG:31985). Levanta
    FileNotFoundError para caminho inexistente e ValueError se faltar a lista ``elements``.
    """
    if isinstance(fonte, Mapping):
        dados = fonte
    else:
        with config.resolver_caminho(fonte).open("r", encoding="utf-8") as f:
            dados = json.load(f)

    if not isinstance(dados, Mapping) or not isinstance(dados.get("elements"), list):
        raise ValueError("Dados Overpass devem conter uma lista na chave 'elements'.")

    vistos: set[tuple[str, int]] = set()
    registros_brutos: list[dict[str, Any]] = []
    geoms_wgs84: list[Any] = []

    for el in dados["elements"]:
        if not isinstance(el, Mapping):
            continue
        osm_type = str(el.get("type", "")).strip()
        if not osm_type or el.get("id") is None:
            continue
        osm_id = int(el["id"])
        if (osm_type, osm_id) in vistos:
            continue
        vistos.add((osm_type, osm_id))

        tags = el.get("tags") or {}
        cats = tuple(classificar_categorias_equipamento(tags))
        if not cats:
            continue

        nome_raw = tags.get("name")
        nome = str(nome_raw).strip() if nome_raw and str(nome_raw).strip() else None
        registros_brutos.append(
            {
                "osm_type": osm_type,
                "osm_id": osm_id,
                "osm_uid": f"{osm_type}/{osm_id}",
                "name": nome,
                "categorias": cats,
            }
        )
        geoms_wgs84.append(construir_geometria_equipamento_wgs84(el))

    if not registros_brutos:
        return (
            pd.DataFrame(columns=list(COLUNAS_ELEMENTOS_EQUIPAMENTOS)),
            gpd.GeoDataFrame(
                columns=list(COLUNAS_EQUIPAMENTOS_GDF), geometry="geometry", crs=config.CRS_METRICO
            ),
        )

    idx_wgs = [i for i, g in enumerate(geoms_wgs84) if g is not None]
    geoms_metricas: list[Any] = [None] * len(registros_brutos)
    if idx_wgs:
        gs_proj = gpd.GeoSeries(
            [geoms_wgs84[i] for i in idx_wgs], crs=config.CRS_WEB
        ).to_crs(config.CRS_METRICO)
        for pos, geom_m in zip(idx_wgs, gs_proj.to_list(), strict=True):
            if _geometria_metrica_valida(geom_m):
                geoms_metricas[pos] = geom_m

    linhas_df = [
        {**reg, "geometria_valida": geom_m is not None}
        for reg, geom_m in zip(registros_brutos, geoms_metricas, strict=True)
    ]
    linhas_gdf = [
        {**reg, "geometry": geom_m}
        for reg, geom_m in zip(registros_brutos, geoms_metricas, strict=True)
        if geom_m is not None
    ]

    df_elementos = pd.DataFrame(linhas_df, columns=list(COLUNAS_ELEMENTOS_EQUIPAMENTOS))
    gdf_equipamentos = gpd.GeoDataFrame(
        linhas_gdf if linhas_gdf else None,
        columns=list(COLUNAS_EQUIPAMENTOS_GDF),
        geometry="geometry",
        crs=config.CRS_METRICO,
    )
    return df_elementos, gdf_equipamentos


def tabela_funil_equipamentos(
    equipamentos: gpd.GeoDataFrame,
    pares: pd.DataFrame,
    df_elementos: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Monta o funil por categoria desde o download até os pares equipamento-espaço.

    Retorna DataFrame com contagens inteiras por categoria. Levanta KeyError para colunas
    ausentes e ValueError para contagens inconsistentes.
    """
    for col in ("osm_uid", "categorias"):
        if col not in equipamentos.columns:
            raise KeyError(f"Coluna '{col}' ausente em equipamentos.")
    for col in ("osm_uid", "categoria", "id_espaco"):
        if col not in pares.columns:
            raise KeyError(f"Coluna '{col}' ausente em pares.")
    if df_elementos is not None:
        for col in ("categorias", "geometria_valida"):
            if col not in df_elementos.columns:
                raise KeyError(f"Coluna '{col}' ausente em df_elementos.")

    linhas: list[dict[str, Any]] = []
    for cat in config.CATEGORIAS_EQUIPAMENTOS:
        uids_validos = [
            str(uid)
            for uid, cats in zip(equipamentos["osm_uid"], equipamentos["categorias"], strict=True)
            if cat in cats
        ]
        n_validos = len(uids_validos)

        if df_elementos is None:
            n_baixados, n_invalidos = n_validos, 0
        else:
            mask_cat = np.array([cat in cats for cats in df_elementos["categorias"]], dtype=bool)
            n_baixados = int(mask_cat.sum())
            n_val_df = int((mask_cat & df_elementos["geometria_valida"].astype(bool)).sum())
            if n_val_df != n_validos or n_baixados < n_validos:
                raise ValueError(f"Contagens inconsistentes entre df_elementos e válidos em {cat}.")
            n_invalidos = n_baixados - n_validos

        sub_pares = pares.loc[pares["categoria"] == cat]
        contagem_por_uid = sub_pares.groupby("osm_uid")["id_espaco"].nunique()
        ks = [int(contagem_por_uid.get(uid, 0)) for uid in uids_validos]
        n_0 = sum(k == 0 for k in ks)
        n_1 = sum(k == 1 for k in ks)
        n_2_mais = sum(k >= 2 for k in ks)

        linhas.append(
            {
                "categoria": cat,
                "n_baixados": n_baixados,
                "n_geometria_invalida": n_invalidos,
                "n_geometria_valida": n_validos,
                "n_assoc_0_espacos": n_0,
                "n_assoc_1_espaco": n_1,
                "n_assoc_2_mais_espacos": n_2_mais,
                "n_associados": n_1 + n_2_mais,
                "n_pares_equipamento_espaco": int(len(sub_pares)),
            }
        )

    return pd.DataFrame(linhas, columns=list(COLUNAS_FUNIL_EQUIPAMENTOS))


def associar_equipamentos_espacos(
    espacos: gpd.GeoDataFrame,
    equipamentos: gpd.GeoDataFrame,
    df_elementos: pd.DataFrame | None = None,
    buffer_m: float = config.BUFFER_EQUIPAMENTOS_M,
    col_id_espaco: str = "id_espaco",
) -> tuple[gpd.GeoDataFrame, pd.DataFrame, pd.DataFrame]:
    """Associa equipamentos às manchas em metros (EPSG:31985) e calcula o score de 0 a 4.

    Retorna ``(espacos_com_estrutura, pares, tabela_funil)``. Levanta KeyError para colunas
    ausentes e ValueError para CRS inválido, buffer negativo ou identificadores duplicados.
    """
    if col_id_espaco not in espacos.columns:
        raise KeyError(f"Coluna '{col_id_espaco}' ausente em espacos.")
    for col in ("osm_uid", "categorias"):
        if col not in equipamentos.columns:
            raise KeyError(f"Coluna '{col}' ausente em equipamentos.")

    if espacos.crs is None or equipamentos.crs is None:
        raise ValueError("Espaços e equipamentos devem possuir CRS projetado definido.")
    if espacos.crs != equipamentos.crs or not espacos.crs.is_projected:
        raise ValueError("Espaços e equipamentos devem compartilhar o mesmo CRS métrico.")
    if buffer_m < 0.0:
        raise ValueError("A faixa de associação em metros não pode ser negativa.")
    if espacos[col_id_espaco].isna().any() or espacos[col_id_espaco].duplicated().any():
        raise ValueError(f"Identificadores nulos ou duplicados em '{col_id_espaco}'.")
    if len(equipamentos) > 0 and (
        equipamentos["osm_uid"].isna().any() or equipamentos["osm_uid"].duplicated().any()
    ):
        raise ValueError("Identificadores 'osm_uid' nulos ou duplicados em equipamentos.")

    saida = espacos.copy()
    ids_espacos = saida[col_id_espaco].to_numpy()
    geoms_esp = saida.geometry.to_numpy()
    pos_por_id = {id_val: idx for idx, id_val in enumerate(ids_espacos)}
    contagens = {
        cat: np.zeros(len(saida), dtype=np.int64) for cat in config.CATEGORIAS_EQUIPAMENTOS
    }
    registros_pares: list[dict[str, Any]] = []

    if len(saida) > 0 and len(equipamentos) > 0:
        arvore = shapely.STRtree(geoms_esp)
        uids_eq = equipamentos["osm_uid"].astype(str).to_numpy()
        cats_eq = equipamentos["categorias"].to_list()
        geoms_eq = equipamentos.geometry.to_numpy()

        for cat in config.CATEGORIAS_EQUIPAMENTOS:
            indices_cat = [i for i, cats in enumerate(cats_eq) if cat in cats]
            if not indices_cat:
                continue
            sub_uids = uids_eq[indices_cat]
            sub_geoms = geoms_eq[indices_cat]

            if cat == "iluminacao":
                idx_eq, idx_esp = arvore.query(sub_geoms, predicate="intersects")
                dists = np.zeros(len(idx_eq), dtype=float)
            else:
                # Distância analítica evita subestimação de cantos do buffer poligonal.
                margem = buffer_m + 1.0
                caixas = [
                    box(
                        float(b[0]) - margem,
                        float(b[1]) - margem,
                        float(b[2]) + margem,
                        float(b[3]) + margem,
                    )
                    for b in shapely.bounds(sub_geoms)
                ]
                cand_eq, cand_esp = arvore.query(caixas)
                if len(cand_eq) == 0:
                    continue
                dists_cand = shapely.distance(sub_geoms[cand_eq], geoms_esp[cand_esp])
                mask_ok = dists_cand <= buffer_m
                idx_eq, idx_esp, dists = cand_eq[mask_ok], cand_esp[mask_ok], dists_cand[mask_ok]

            pares_vistos: set[tuple[str, Any]] = set()
            for i_e, i_s, d_m in zip(idx_eq, idx_esp, dists, strict=True):
                uid_val, id_esp_val = str(sub_uids[int(i_e)]), ids_espacos[int(i_s)]
                if (uid_val, id_esp_val) in pares_vistos:
                    continue
                pares_vistos.add((uid_val, id_esp_val))
                contagens[cat][pos_por_id[id_esp_val]] += 1
                registros_pares.append(
                    {
                        "osm_uid": uid_val,
                        "categoria": cat,
                        "id_espaco": id_esp_val,
                        "dist_m": float(d_m),
                    }
                )

    soma_flags = np.zeros(len(saida), dtype=np.int64)
    for cat in config.CATEGORIAS_EQUIPAMENTOS:
        col_flag = config.COLS_PRESENCA_EQUIPAMENTOS[cat]
        saida[col_flag] = (contagens[cat] > 0).astype(bool)
        saida[config.COLS_CONTAGEM_EQUIPAMENTOS[cat]] = contagens[cat]
        soma_flags += saida[col_flag].to_numpy(dtype=np.int64)
    saida[config.COL_SCORE_ESTRUTURA] = soma_flags

    pares_df = pd.DataFrame(registros_pares, columns=list(COLUNAS_PARES_ASSOCIACAO))
    funil_df = tabela_funil_equipamentos(equipamentos, pares_df, df_elementos=df_elementos)
    return saida, pares_df, funil_df


def _validar_porte(espacos: pd.DataFrame, col_porte: str) -> list[str]:
    if col_porte not in espacos.columns:
        raise KeyError(f"Coluna '{col_porte}' ausente em espacos.")
    if espacos[col_porte].isna().any():
        raise ValueError(f"Coluna '{col_porte}' contém valores nulos.")
    portes_validos = list(config.PORTES_ESPACOS_M2.keys())
    if not set(espacos[col_porte].astype(str)).issubset(set(portes_validos)):
        raise ValueError(f"Valores desconhecidos em '{col_porte}'.")
    return portes_validos


def tabela_presenca_por_porte(
    espacos: pd.DataFrame,
    col_porte: str = "porte",
) -> pd.DataFrame:
    """Calcula a presença por categoria, por porte do espaço e no total (em %).

    Retorna DataFrame com ``categoria``, ``porte``, ``n_espacos``, ``n_com`` e ``percentual``.
    Levanta KeyError para colunas ausentes e ValueError para nulos ou portes inválidos.
    """
    portes_ordem = _validar_porte(espacos, col_porte)
    for cat in config.CATEGORIAS_EQUIPAMENTOS:
        col_flag = config.COLS_PRESENCA_EQUIPAMENTOS[cat]
        if col_flag not in espacos.columns:
            raise KeyError(f"Coluna '{col_flag}' ausente em espacos.")
        if espacos[col_flag].isna().any():
            raise ValueError(f"Coluna '{col_flag}' contém valores nulos.")

    serie_porte = espacos[col_porte].astype(str)
    linhas: list[dict[str, Any]] = []
    for cat in config.CATEGORIAS_EQUIPAMENTOS:
        flags = espacos[config.COLS_PRESENCA_EQUIPAMENTOS[cat]].astype(bool)
        for porte in [*portes_ordem, "Total"]:
            sub = flags if porte == "Total" else flags.loc[serie_porte == porte]
            n_esp, n_com = int(len(sub)), int(sub.sum())
            pct = 100.0 * n_com / n_esp if n_esp > 0 else float("nan")
            linhas.append(
                {
                    "categoria": cat,
                    "porte": porte,
                    "n_espacos": n_esp,
                    "n_com": n_com,
                    "percentual": pct,
                }
            )
    return pd.DataFrame(linhas, columns=list(COLUNAS_PRESENCA_POR_PORTE))


def tabela_score_por_porte(
    espacos: pd.DataFrame,
    col_porte: str = "porte",
    col_score: str = config.COL_SCORE_ESTRUTURA,
) -> pd.DataFrame:
    """Calcula a distribuição do score de estrutura (0 a 4) por porte e no total (em %).

    Retorna DataFrame com ``porte``, ``score_estrutura``, ``n_espacos_porte``, ``n_espacos``
    e ``percentual``. Levanta KeyError para coluna ausente e ValueError para dados inválidos.
    """
    portes_ordem = _validar_porte(espacos, col_porte)
    if col_score not in espacos.columns:
        raise KeyError(f"Coluna '{col_score}' ausente em espacos.")
    if espacos[col_score].isna().any():
        raise ValueError(f"Coluna '{col_score}' contém valores nulos.")

    scores_num = espacos[col_score].to_numpy(dtype=float)
    n_max = len(config.CATEGORIAS_EQUIPAMENTOS)
    if np.any(scores_num % 1 != 0) or np.any((scores_num < 0) | (scores_num > n_max)):
        raise ValueError(f"Coluna '{col_score}' deve conter inteiros entre 0 e {n_max}.")

    scores_int = scores_num.astype(int)
    serie_porte = espacos[col_porte].astype(str).to_numpy()
    linhas: list[dict[str, Any]] = []
    for porte in [*portes_ordem, "Total"]:
        sub = scores_int if porte == "Total" else scores_int[serie_porte == porte]
        n_porte = int(len(sub))
        for s in range(n_max + 1):
            n_s = int(np.sum(sub == s))
            pct = 100.0 * n_s / n_porte if n_porte > 0 else float("nan")
            linhas.append(
                {
                    "porte": porte,
                    "score_estrutura": s,
                    "n_espacos_porte": n_porte,
                    "n_espacos": n_s,
                    "percentual": pct,
                }
            )
    return pd.DataFrame(linhas, columns=list(COLUNAS_SCORE_POR_PORTE))


def verificar_equipamentos(
    espacos: pd.DataFrame,
    tabela_funil: pd.DataFrame,
    col_score: str = config.COL_SCORE_ESTRUTURA,
) -> None:
    """Verifica silenciosamente o score (0 a 4), flags, contagens e fechamento do funil.

    Levanta KeyError para coluna ausente em ``espacos`` e AssertionError em inconsistência.
    """
    for col in (
        col_score,
        *config.COLS_PRESENCA_EQUIPAMENTOS.values(),
        *config.COLS_CONTAGEM_EQUIPAMENTOS.values(),
    ):
        if col not in espacos.columns:
            raise KeyError(f"Coluna '{col}' ausente em espacos.")

    for col in COLUNAS_FUNIL_EQUIPAMENTOS:
        if col not in tabela_funil.columns:
            raise AssertionError(f"Coluna '{col}' ausente em tabela_funil.")
    if list(tabela_funil["categoria"]) != list(config.CATEGORIAS_EQUIPAMENTOS):
        raise AssertionError("Categorias ausentes ou fora de ordem em tabela_funil.")

    scores = espacos[col_score].to_numpy(dtype=float)
    n_max = len(config.CATEGORIAS_EQUIPAMENTOS)
    if np.isnan(scores).any() or np.any(scores % 1 != 0) or np.any((scores < 0) | (scores > n_max)):
        raise AssertionError("Score inválido ou fora do intervalo de 0 a 4.")

    soma_flags = np.zeros(len(espacos), dtype=np.int64)
    for cat in config.CATEGORIAS_EQUIPAMENTOS:
        col_flag = config.COLS_PRESENCA_EQUIPAMENTOS[cat]
        col_n = config.COLS_CONTAGEM_EQUIPAMENTOS[cat]
        if espacos[col_flag].isna().any() or espacos[col_n].isna().any():
            raise AssertionError(f"Valores nulos em '{col_flag}' ou '{col_n}'.")
        cont = espacos[col_n].to_numpy(dtype=float)
        if np.any(cont % 1 != 0) or np.any(cont < 0):
            raise AssertionError(f"Contagens inválidas em '{col_n}'.")
        flags = espacos[col_flag].astype(bool).to_numpy()
        if not np.array_equal(flags, cont > 0):
            raise AssertionError(f"Flag '{col_flag}' diverge de '{col_n} > 0'.")
        soma_flags += flags.astype(np.int64)

    if not np.array_equal(scores.astype(np.int64), soma_flags):
        raise AssertionError("Coluna score_estrutura diverge da soma das quatro categorias.")

    for _, linha in tabela_funil.iterrows():
        cat = str(linha["categoria"])
        n_bx, n_inv = int(linha["n_baixados"]), int(linha["n_geometria_invalida"])
        n_val = int(linha["n_geometria_valida"])
        n_0, n_1 = int(linha["n_assoc_0_espacos"]), int(linha["n_assoc_1_espaco"])
        n_2, n_assoc = int(linha["n_assoc_2_mais_espacos"]), int(linha["n_associados"])
        n_pares = int(linha["n_pares_equipamento_espaco"])

        if min(n_bx, n_inv, n_val, n_0, n_1, n_2, n_assoc, n_pares) < 0:
            raise AssertionError(f"Contagem negativa no funil para '{cat}'.")
        if n_bx != n_val + n_inv or n_val != n_0 + n_1 + n_2 or n_assoc != n_1 + n_2:
            raise AssertionError(f"Funil não fecha para '{cat}'.")
        if n_pares < n_1 + 2 * n_2 or (n_assoc == 0 and n_pares != 0):
            raise AssertionError(f"Contagem de pares inconsistente no funil para '{cat}'.")
        if n_pares != int(espacos[config.COLS_CONTAGEM_EQUIPAMENTOS[cat]].sum()):
            raise AssertionError(f"Soma de pares em espacos diverge do funil para '{cat}'.")
