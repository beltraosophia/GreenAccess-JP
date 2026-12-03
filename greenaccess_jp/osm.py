"""Consulta Overpass, geometrias, diagnóstico por tag, fusão de manchas e filtro de área."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import linemerge, polygonize, unary_union

from greenaccess_jp import config, dataset

ORDEM_TAGS_CANDIDATAS = (
    "leisure=park",
    "leisure=garden",
    "leisure=nature_reserve",
    "leisure=recreation_ground",
    "place=square",
)


def calcular_bbox_consulta_wgs84(
    gdf_setores_31985: gpd.GeoDataFrame,
    buffer_m: float = config.BUFFER_BBOX_M,
) -> tuple[float, float, float, float]:
    """Calcula a bbox (sul, oeste, norte, leste) em EPSG:4326: setores urbanos + margem (m)."""
    gdf_m = (
        gdf_setores_31985
        if gdf_setores_31985.crs and gdf_setores_31985.crs.to_string() == config.CRS_METRICO
        else gdf_setores_31985.to_crs(config.CRS_METRICO)
    )
    minx, miny, maxx, maxy = gdf_m.total_bounds
    caixa_metrica = box(minx - buffer_m, miny - buffer_m, maxx + buffer_m, maxy + buffer_m)
    caixa_wgs84 = gpd.GeoSeries([caixa_metrica], crs=config.CRS_METRICO).to_crs(config.CRS_WEB)
    lon_min, lat_min, lon_max, lat_max = caixa_wgs84.total_bounds
    return (
        round(float(lat_min), 6),
        round(float(lon_min), 6),
        round(float(lat_max), 6),
        round(float(lon_max), 6),
    )


def montar_query_espacos_overpass(
    bbox: tuple[float, float, float, float],
    snapshot: str = config.OSM_SNAPSHOT,
) -> str:
    """Monta a consulta Overpass QL com snapshot fixo e bbox (sul, oeste, norte, leste)."""
    sul, oeste, norte, leste = bbox
    bbox_str = f"{sul},{oeste},{norte},{leste}"
    tags_leisure = "|".join(config.OSM_TAGS_LEISURE)
    return (
        f'[out:json][timeout:300][date:"{snapshot}"];\n'
        f"(\n"
        f'  nwr["leisure"~"^({tags_leisure})$"]({bbox_str});\n'
        f'  nwr["place"="square"]({bbox_str});\n'
        f");\n"
        f"out geom;\n"
    )


def baixar_espacos_osm_brutos(
    gdf_setores_31985: gpd.GeoDataFrame,
    snapshot: str = config.OSM_SNAPSHOT,
    destino: Path | str = config.RAW_DIR / config.OSM_ESPACOS_RAW_FILENAME,
    forcar: bool = False,
) -> tuple[Path, tuple[float, float, float, float], str]:
    """Executa (ou reutiliza do cache) a consulta Overpass dos espaços candidatos."""
    bbox = calcular_bbox_consulta_wgs84(gdf_setores_31985, buffer_m=config.BUFFER_BBOX_M)
    query = montar_query_espacos_overpass(bbox=bbox, snapshot=snapshot)
    caminho_rel = dataset.consultar_overpass_cache(
        query=query,
        snapshot=snapshot,
        destino=destino,
        bbox=bbox,
        forcar=forcar,
    )
    return caminho_rel, bbox, query


def _extrair_partes_poligonais(geom: Any) -> Polygon | MultiPolygon | None:
    """Garante geometria válida e extrai apenas componentes Polygon/MultiPolygon com área > 0."""
    if geom is None or geom.is_empty:
        return None
    geom_valida = shapely.make_valid(geom)
    if geom_valida.is_empty:
        return None
    if isinstance(geom_valida, (Polygon, MultiPolygon)):
        return geom_valida if geom_valida.area > 0 else None
    if hasattr(geom_valida, "geoms"):
        poligonos = [
            g for g in geom_valida.geoms if isinstance(g, (Polygon, MultiPolygon)) and g.area > 0
        ]
        if not poligonos:
            return None
        unido = unary_union(poligonos)
        if isinstance(unido, (Polygon, MultiPolygon)) and not unido.is_empty and unido.area > 0:
            return unido
    return None


def construir_poligono_elemento_osm(
    elemento: dict[str, Any],
) -> tuple[Polygon | MultiPolygon | None, bool, str | None]:
    """Converte um elemento Overpass (way ou relation com 'out geom') em polígono sem buracos.

    Retorna:
      - geometria poligonal em WGS84 (ou None se não formar polígono válido)
      - tinha_buraco (True se relação multipolígono possuía membros 'inner')
      - motivo_falha (None se válido, ou código do motivo de falha)
    """
    tipo = elemento.get("type")
    if tipo == "node":
        return None, False, "no_pontual"

    if tipo == "way":
        geom_pts = elemento.get("geometry") or []
        coords = [
            (float(pt["lon"]), float(pt["lat"])) for pt in geom_pts if "lon" in pt and "lat" in pt
        ]
        if len(coords) < 4:
            return None, False, "via_menos_4_vertices"
        if coords[0] != coords[-1]:
            return None, False, "via_aberta_linear"
        try:
            bruto = Polygon(coords)
            poligono = _extrair_partes_poligonais(bruto)
            if poligono is None:
                return None, False, "poligono_degenerado"
            return poligono, False, None
        except Exception:
            return None, False, "erro_construcao_via"

    if tipo == "relation":
        membros = elemento.get("members") or []
        membros_inner = [
            m
            for m in membros
            if m.get("type") == "way" and m.get("role") == "inner" and m.get("geometry")
        ]
        tinha_buraco = len(membros_inner) > 0

        membros_outer = [
            m
            for m in membros
            if m.get("type") == "way" and m.get("role", "") in ("outer", "") and m.get("geometry")
        ]
        if not membros_outer:
            return None, tinha_buraco, "relacao_sem_outer"

        linhas_outer: list[LineString] = []
        poligonos_diretos: list[Polygon] = []
        for m in membros_outer:
            coords = [
                (float(pt["lon"]), float(pt["lat"]))
                for pt in m.get("geometry", [])
                if "lon" in pt and "lat" in pt
            ]
            if len(coords) >= 2:
                linhas_outer.append(LineString(coords))
            if len(coords) >= 4 and coords[0] == coords[-1]:
                try:
                    p = _extrair_partes_poligonais(Polygon(coords))
                    if p is not None:
                        poligonos_diretos.append(p)
                except Exception:
                    pass

        if not linhas_outer and not poligonos_diretos:
            return None, tinha_buraco, "relacao_sem_geometria_outer"

        try:
            merged_lines = linemerge(linhas_outer) if linhas_outer else None
            poligonos_costurados = (
                list(polygonize(merged_lines)) if merged_lines is not None else []
            )
            todos_poligonos = [*poligonos_costurados, *poligonos_diretos]
            if not todos_poligonos:
                return None, tinha_buraco, "relacao_outer_nao_fechado"
            unido = unary_union(todos_poligonos)
            poligono = _extrair_partes_poligonais(unido)
            if poligono is None:
                return None, tinha_buraco, "relacao_poligono_degenerado"
            return poligono, tinha_buraco, None
        except Exception:
            return None, tinha_buraco, "erro_construcao_relacao"

    return None, False, "tipo_desconhecido"


def classificar_tags_candidatas(tags: dict[str, Any]) -> list[str]:
    """Retorna a lista de tags candidatas presentes no dicionário de tags do elemento OSM."""
    encontradas: list[str] = []
    leisure_val = str(tags.get("leisure", "")).strip()
    if leisure_val in config.OSM_TAGS_LEISURE:
        encontradas.append(f"leisure={leisure_val}")
    place_val = str(tags.get("place", "")).strip()
    if place_val in config.OSM_TAGS_PLACE:
        encontradas.append(f"place={place_val}")
    return encontradas


def extrair_elementos_brutos_osm(
    caminho_json: Path | str = config.RAW_DIR / config.OSM_ESPACOS_RAW_FILENAME,
) -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    """Lê o JSON bruto do Overpass, converte vias/relações em polígonos e calcula áreas.

    Retorna:
      - df_elementos: todos os elementos retornados (nós, vias, relações), com flags e área
      - gdf_poligonos: apenas os elementos com polígono válido em EPSG:31985
    """
    caminho_abs = config.resolver_caminho(caminho_json)
    with caminho_abs.open("r", encoding="utf-8") as f:
        dados = json.load(f)

    elementos = dados.get("elements", [])
    registros: list[dict[str, Any]] = []

    for el in elementos:
        osm_type = str(el.get("type", ""))
        osm_id = int(el.get("id", 0))
        osm_uid = f"{osm_type}/{osm_id}"
        tags = el.get("tags") or {}

        tags_cand = classificar_tags_candidatas(tags)
        tag_principal = tags_cand[0] if tags_cand else "outra"
        multiplas_tags = len(tags_cand) > 1

        nome_raw = tags.get("name")
        nome = str(nome_raw).strip() if nome_raw and str(nome_raw).strip() else None

        access_raw = tags.get("access")
        access = str(access_raw).strip() if access_raw and str(access_raw).strip() else None

        chaves_ignorar = {"leisure", "place", "name", "access"}
        outras_tags_dict = {k: v for k, v in sorted(tags.items()) if k not in chaves_ignorar}
        outras_tags_str = (
            ", ".join(f"{k}={v}" for k, v in outras_tags_dict.items())
            if outras_tags_dict
            else "(nenhuma)"
        )

        geom_wgs84, tinha_buraco, motivo_falha = construir_poligono_elemento_osm(el)
        poligono_valido = geom_wgs84 is not None

        registros.append(
            {
                "osm_uid": osm_uid,
                "osm_type": osm_type,
                "osm_id": osm_id,
                "tag": tag_principal,
                "tags_candidatas": ", ".join(tags_cand),
                "multiplas_tags_candidatas": multiplas_tags,
                "name": nome,
                "com_nome": nome is not None,
                "access": access,
                "com_access": access is not None,
                "valores_access": access if access is not None else "(sem tag access)",
                "access_restrito": access in config.OSM_ACCESS_EXCLUIR if access else False,
                "outras_tags": outras_tags_str,
                "tinha_buraco": tinha_buraco,
                "poligono_valido": poligono_valido,
                "motivo_falha_geom": motivo_falha,
                "geometry": geom_wgs84,
            }
        )

    df_todos = pd.DataFrame(registros)
    if df_todos.empty:
        gdf_vazio = gpd.GeoDataFrame(df_todos, geometry="geometry", crs=config.CRS_METRICO)
        return df_todos, gdf_vazio

    mask_val = df_todos["poligono_valido"].astype(bool)
    gdf_val = gpd.GeoDataFrame(
        df_todos.loc[mask_val].copy(), geometry="geometry", crs=config.CRS_WEB
    ).to_crs(config.CRS_METRICO)
    gdf_val["area_m2"] = gdf_val.geometry.area
    gdf_val["abaixo_500m2"] = gdf_val["area_m2"] < config.AREA_MINIMA_M2

    df_todos["area_m2"] = np.nan
    df_todos.loc[mask_val, "area_m2"] = gdf_val["area_m2"].to_numpy()
    df_todos["abaixo_500m2"] = False
    df_todos.loc[mask_val, "abaixo_500m2"] = gdf_val["abaixo_500m2"].to_numpy()

    df_sem_geom = df_todos.drop(columns=["geometry"]).copy()
    return df_sem_geom, gdf_val.reset_index(drop=True)


def resumir_contagens_por_tag(df_elementos: pd.DataFrame) -> pd.DataFrame:
    """Gera a tabela diagnóstica de contagens e áreas por tag candidata."""
    linhas: list[dict[str, Any]] = []
    for tag in ORDEM_TAGS_CANDIDATAS:
        sub = df_elementos[df_elementos["tag"] == tag]
        val = sub[sub["poligono_valido"]]
        areas = val["area_m2"].dropna()

        n_elem = len(sub)
        n_nos = int((sub["osm_type"] == "node").sum())
        n_vias = int((sub["osm_type"] == "way").sum())
        n_rel = int((sub["osm_type"] == "relation").sum())
        n_pol_val = len(val)
        n_falha_via_rel = int(((sub["osm_type"] != "node") & (~sub["poligono_valido"])).sum())
        n_com_nome = int(val["com_nome"].sum())
        n_com_access = int(val["com_access"].sum())
        n_access_restrito = int(val["access_restrito"].sum())
        dist_access = val.loc[val["com_access"], "access"].value_counts().to_dict()
        n_menor_500 = int(val["abaixo_500m2"].sum())
        n_maior_igual_500 = int((~val["abaixo_500m2"]).sum())
        n_rel_buraco = int(((sub["osm_type"] == "relation") & sub["tinha_buraco"]).sum())

        linhas.append(
            {
                "tag": tag,
                "n_elementos_total": n_elem,
                "n_nodes": n_nos,
                "n_ways": n_vias,
                "n_relations": n_rel,
                "poligonos_validos": n_pol_val,
                "falhas_way_relation": n_falha_via_rel,
                "com_nome": n_com_nome,
                "pct_com_nome": round(100.0 * n_com_nome / n_pol_val, 1) if n_pol_val else 0.0,
                "com_access": n_com_access,
                "access_private_ou_no": n_access_restrito,
                "valores_access": str(dist_access) if dist_access else "{}",
                "area_q25_m2": round(float(areas.quantile(0.25)), 1) if len(areas) else np.nan,
                "area_mediana_m2": round(float(areas.median()), 1) if len(areas) else np.nan,
                "area_q75_m2": round(float(areas.quantile(0.75)), 1) if len(areas) else np.nan,
                "area_max_m2": round(float(areas.max()), 1) if len(areas) else np.nan,
                "poligonos_menor_500m2": n_menor_500,
                "poligonos_maior_igual_500m2": n_maior_igual_500,
                "relacoes_com_anel_interno": n_rel_buraco,
            }
        )
    return pd.DataFrame(linhas)


def selecionar_exemplos_tag_risco(
    gdf_poligonos: gpd.GeoDataFrame,
    tag: str,
    n_total: int = 5,
    n_maiores: int = 3,
) -> pd.DataFrame:
    """Seleciona n_total exemplos de uma tag de risco, incluindo obrigatoriamente os n_maiores."""
    sub = gdf_poligonos[gdf_poligonos["tag"] == tag].sort_values("area_m2", ascending=False).copy()
    if sub.empty:
        return pd.DataFrame(
            columns=["tag", "osm_uid", "name", "area_m2", "access", "abaixo_500m2", "tinha_buraco"]
        )

    maiores = sub.head(n_maiores)
    restante = sub.iloc[n_maiores:]
    n_faltam = max(0, n_total - len(maiores))

    if n_faltam > 0 and not restante.empty:
        com_nome = restante[restante["com_nome"]]
        sem_nome = restante[~restante["com_nome"]]
        escolhidos_extra = pd.concat([com_nome, sem_nome]).head(n_faltam)
        selecionados = pd.concat([maiores, escolhidos_extra], ignore_index=True)
    else:
        selecionados = maiores.reset_index(drop=True)

    selecionados["area_m2"] = selecionados["area_m2"].round(1)
    selecionados["nome_exibicao"] = selecionados["name"].fillna("(sem nome)")
    selecionados["access_exibicao"] = selecionados["access"].fillna("(sem tag access)")
    return selecionados[
        [
            "tag",
            "osm_uid",
            "nome_exibicao",
            "area_m2",
            "access_exibicao",
            "outras_tags",
            "abaixo_500m2",
            "tinha_buraco",
        ]
    ]


def montar_query_diagnostico_nomes_overpass(
    bbox: tuple[float, float, float, float],
    snapshot: str = config.OSM_SNAPSHOT,
) -> str:
    """Monta consulta Overpass QL de diagnóstico: nome começando com Praça ou Parque."""
    sul, oeste, norte, leste = bbox
    bbox_str = f"{sul},{oeste},{norte},{leste}"
    return (
        f'[out:json][timeout:300][date:"{snapshot}"];\n'
        f"(\n"
        f'  nwr["name"~"^(Praça|Praca|Parque)",i]({bbox_str});\n'
        f");\n"
        f"out geom;\n"
    )


def baixar_diagnostico_nomes_osm(
    gdf_setores_31985: gpd.GeoDataFrame,
    snapshot: str = config.OSM_SNAPSHOT,
    destino: Path | str = config.RAW_DIR / config.OSM_DIAGNOSTICO_NOMES_RAW_FILENAME,
    forcar: bool = False,
) -> tuple[Path, tuple[float, float, float, float], str]:
    """Executa (ou reutiliza do cache) a consulta Overpass diagnóstica por nome (Praça/Parque)."""
    bbox = calcular_bbox_consulta_wgs84(gdf_setores_31985, buffer_m=config.BUFFER_BBOX_M)
    query = montar_query_diagnostico_nomes_overpass(bbox=bbox, snapshot=snapshot)
    caminho_rel = dataset.consultar_overpass_cache(
        query=query,
        snapshot=snapshot,
        destino=destino,
        bbox=bbox,
        forcar=forcar,
    )
    return caminho_rel, bbox, query


def classificar_tag_diagnostico(tags: dict[str, Any]) -> str:
    """Resume a tag principal de um polígono fora do conjunto mantido (completude)."""
    for chave_prioritaria in (
        "leisure",
        "landuse",
        "place",
        "amenity",
        "building",
        "tourism",
        "natural",
        "highway",
        "boundary",
        "historic",
        "shop",
        "office",
    ):
        if chave_prioritaria in tags:
            return f"{chave_prioritaria}={tags[chave_prioritaria]}"
    chaves_ignorar = {"name", "name:pt", "alt_name", "loc_name", "old_name", "source"}
    outras = [
        f"{k}={v}"
        for k, v in sorted(tags.items())
        if k not in chaves_ignorar and not k.startswith("addr:")
    ]
    if outras:
        return outras[0]
    return "(apenas name/endereço)"


def diagnosticar_pracas_parques_fora_conjunto(
    caminho_json_nomes: Path | str = config.RAW_DIR / config.OSM_DIAGNOSTICO_NOMES_RAW_FILENAME,
    gdf_poligonos_candidatos: gpd.GeoDataFrame | None = None,
    tags_mantidas: tuple[str, ...] = config.OSM_TAGS_MANTIDAS,
) -> tuple[pd.DataFrame, gpd.GeoDataFrame, pd.DataFrame]:
    """Analisa elementos com nome iniciado por 'Praça' ou 'Parque' fora das tags mantidas.

    Retorna:
      - df_todos: todos os elementos retornados pela consulta diagnóstica
      - gdf_fora: polígonos válidos (EPSG:31985) cujas tags NÃO estão em tags_mantidas
      - df_resumo_tags: resumo agrupado por tag principal dos polígonos fora do conjunto mantido
    """
    caminho_abs = config.resolver_caminho(caminho_json_nomes)
    with caminho_abs.open("r", encoding="utf-8") as f:
        dados = json.load(f)

    elementos = dados.get("elements", [])
    registros: list[dict[str, Any]] = []

    for el in elementos:
        osm_type = str(el.get("type", ""))
        osm_id = int(el.get("id", 0))
        osm_uid = f"{osm_type}/{osm_id}"
        tags = el.get("tags") or {}
        nome = str(tags.get("name", "")).strip()

        tags_cand = classificar_tags_candidatas(tags)
        no_conjunto_mantido = any(t in tags_mantidas for t in tags_cand)
        tag_diagnostico = classificar_tag_diagnostico(tags)

        chaves_ignorar = {"name"}
        todas_tags_str = (
            ", ".join(f"{k}={v}" for k, v in sorted(tags.items()) if k not in chaves_ignorar)
            or "(apenas name)"
        )

        geom_wgs84, tinha_buraco, motivo_falha = construir_poligono_elemento_osm(el)
        poligono_valido = geom_wgs84 is not None

        nome_lower = nome.lower()
        prefixo_exato = (
            nome_lower.startswith("praça ")
            or nome_lower == "praça"
            or nome_lower.startswith("praca ")
            or nome_lower == "praca"
            or nome_lower.startswith("parque ")
            or nome_lower == "parque"
        )

        registros.append(
            {
                "osm_uid": osm_uid,
                "osm_type": osm_type,
                "osm_id": osm_id,
                "name": nome,
                "prefixo_palavra_exata": prefixo_exato,
                "no_conjunto_mantido": no_conjunto_mantido,
                "tags_candidatas": ", ".join(tags_cand) if tags_cand else "(nenhuma)",
                "tag_principal": tag_diagnostico,
                "leisure": tags.get("leisure"),
                "landuse": tags.get("landuse"),
                "place": tags.get("place"),
                "amenity": tags.get("amenity"),
                "access": tags.get("access"),
                "todas_tags": todas_tags_str,
                "poligono_valido": poligono_valido,
                "motivo_falha_geom": motivo_falha,
                "tinha_buraco": tinha_buraco,
                "geometry": geom_wgs84,
            }
        )

    df_todos = pd.DataFrame(registros)
    if df_todos.empty:
        gdf_vazio = gpd.GeoDataFrame(df_todos, geometry="geometry", crs=config.CRS_METRICO)
        return df_todos, gdf_vazio, pd.DataFrame()

    mask_pol_fora = df_todos["poligono_valido"] & (~df_todos["no_conjunto_mantido"])
    gdf_fora = gpd.GeoDataFrame(
        df_todos.loc[mask_pol_fora].copy(), geometry="geometry", crs=config.CRS_WEB
    ).to_crs(config.CRS_METRICO)
    gdf_fora["area_m2"] = gdf_fora.geometry.area
    gdf_fora["abaixo_500m2"] = gdf_fora["area_m2"] < config.AREA_MINIMA_M2

    if gdf_poligonos_candidatos is not None and not gdf_poligonos_candidatos.empty:
        gdf_mantidos = gdf_poligonos_candidatos[gdf_poligonos_candidatos["tag"].isin(tags_mantidas)]
        if not gdf_mantidos.empty:
            uniao_mantidos = gdf_mantidos.geometry.union_all()
            gdf_fora["intersepta_mantido"] = gdf_fora.geometry.intersects(uniao_mantidos)
        else:
            gdf_fora["intersepta_mantido"] = False
    else:
        gdf_fora["intersepta_mantido"] = False

    gdf_fora = gdf_fora.sort_values("area_m2", ascending=False).reset_index(drop=True)

    resumo_rows: list[dict[str, Any]] = []
    for tag_p, grp in gdf_fora.groupby("tag_principal", dropna=False):
        areas = grp["area_m2"]
        resumo_rows.append(
            {
                "tag_principal": tag_p,
                "n_poligonos": len(grp),
                "n_maior_igual_500m2": int((~grp["abaixo_500m2"]).sum()),
                "n_menor_500m2": int(grp["abaixo_500m2"].sum()),
                "n_intersepta_mantido": int(grp["intersepta_mantido"].sum()),
                "area_min_m2": round(float(areas.min()), 1),
                "area_mediana_m2": round(float(areas.median()), 1),
                "area_max_m2": round(float(areas.max()), 1),
            }
        )
    df_resumo = (
        pd.DataFrame(resumo_rows)
        .sort_values(["n_poligonos", "area_max_m2"], ascending=[False, False])
        .reset_index(drop=True)
    )

    return df_todos.drop(columns=["geometry"]), gdf_fora, df_resumo


def _nome_comeca_com_praca(nome: str | None) -> bool:
    """Retorna True se o nome começa com a palavra 'Praça' ou 'Praca' (insensível a caixa)."""
    if not nome:
        return False
    n = str(nome).strip().lower()
    return n == "praça" or n.startswith("praça ") or n == "praca" or n.startswith("praca ")


def selecionar_poligonos_regra_alternativa(
    gdf_diag_fora: gpd.GeoDataFrame,
    tags_alternativas: tuple[str, ...] = config.OSM_TAGS_ALTERNATIVAS_PRACA,
    area_minima_m2: float = config.AREA_MINIMA_M2,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Separa os polígonos fora do conjunto mantido: incluídos pela regra e descartados.

    Regra explícita: nome começando com 'Praça'/'Praca', tag principal em tags_alternativas
    (landuse=recreation_ground ou highway=pedestrian) e area_m2 >= 500.
    """
    mask_regra = (
        gdf_diag_fora["name"].apply(_nome_comeca_com_praca)
        & gdf_diag_fora["tag_principal"].isin(tags_alternativas)
        & (gdf_diag_fora["area_m2"] >= area_minima_m2)
    )
    gdf_incluidos = gdf_diag_fora.loc[mask_regra].copy().reset_index(drop=True)
    gdf_excluidos = gdf_diag_fora.loc[~mask_regra].copy().reset_index(drop=True)
    return gdf_incluidos, gdf_excluidos


def verificar_adjacencia_poligonos_alternativos(
    gdf_incluidos_alt: gpd.GeoDataFrame,
) -> pd.DataFrame:
    """Calcula distância par a par (m, EPSG:31985) e interseção entre polígonos da regra."""
    linhas: list[dict[str, Any]] = []
    n = len(gdf_incluidos_alt)
    for i in range(n):
        for j in range(i + 1, n):
            r_i = gdf_incluidos_alt.iloc[i]
            r_j = gdf_incluidos_alt.iloc[j]
            dist_m = float(r_i.geometry.distance(r_j.geometry))
            se_tocam = bool(
                r_i.geometry.intersects(r_j.geometry) or r_i.geometry.touches(r_j.geometry)
            )
            linhas.append(
                {
                    "osm_uid_1": r_i["osm_uid"],
                    "nome_1": r_i["name"],
                    "area_1_m2": round(float(r_i["area_m2"]), 1),
                    "osm_uid_2": r_j["osm_uid"],
                    "nome_2": r_j["name"],
                    "area_2_m2": round(float(r_j["area_m2"]), 1),
                    "se_tocam_ou_sobrepoem": se_tocam,
                    "distancia_borda_a_borda_m": round(dist_m, 1),
                }
            )
    return pd.DataFrame(linhas).sort_values("distancia_borda_a_borda_m").reset_index(drop=True)


def diagnosticar_nao_poligonos_por_nome(
    caminho_json_nomes: Path | str = config.RAW_DIR / config.OSM_DIAGNOSTICO_NOMES_RAW_FILENAME,
    gdf_poligonos_candidatos: gpd.GeoDataFrame | None = None,
    gdf_incluidos_alt: gpd.GeoDataFrame | None = None,
    caminho_json_espacos: Path | str = config.RAW_DIR / config.OSM_ESPACOS_RAW_FILENAME,
    tags_mantidas: tuple[str, ...] = config.OSM_TAGS_MANTIDAS,
) -> dict[str, pd.DataFrame]:
    """Classifica elementos não poligonais da consulta por nome e analisa a posição dos nós."""
    caminho_abs = config.resolver_caminho(caminho_json_nomes)
    with caminho_abs.open("r", encoding="utf-8") as f:
        dados = json.load(f)

    partes_mantidas: list[gpd.GeoDataFrame] = []
    if gdf_poligonos_candidatos is not None and not gdf_poligonos_candidatos.empty:
        sub_padrao = gdf_poligonos_candidatos[
            gdf_poligonos_candidatos["tag"].isin(tags_mantidas)
            & (~gdf_poligonos_candidatos["access_restrito"])
        ][["osm_uid", "name", "tag", "area_m2", "geometry"]].copy()
        partes_mantidas.append(sub_padrao)
    if gdf_incluidos_alt is not None and not gdf_incluidos_alt.empty:
        sub_alt = (
            gdf_incluidos_alt[["osm_uid", "name", "tag_principal", "area_m2", "geometry"]]
            .rename(columns={"tag_principal": "tag"})
            .copy()
        )
        partes_mantidas.append(sub_alt)

    if partes_mantidas:
        gdf_base_mantida = gpd.GeoDataFrame(
            pd.concat(partes_mantidas, ignore_index=True),
            geometry="geometry",
            crs=config.CRS_METRICO,
        )
    else:
        gdf_base_mantida = gpd.GeoDataFrame(
            columns=["osm_uid", "name", "tag", "area_m2", "geometry"],
            geometry="geometry",
            crs=config.CRS_METRICO,
        )

    registros_nao_pol: list[dict[str, Any]] = []
    registros_nos: list[dict[str, Any]] = []
    registros_vias_rel_abertas: list[dict[str, Any]] = []

    for el in dados.get("elements", []):
        geom_wgs84, _, motivo_falha = construir_poligono_elemento_osm(el)
        if geom_wgs84 is not None:
            continue

        osm_type = str(el.get("type", ""))
        osm_id = int(el.get("id", 0))
        osm_uid = f"{osm_type}/{osm_id}"
        tags = el.get("tags") or {}
        nome = str(tags.get("name", "")).strip()
        tag_principal = classificar_tag_diagnostico(tags)
        chaves_ignorar = {"name"}
        todas_tags_str = (
            ", ".join(f"{k}={v}" for k, v in sorted(tags.items()) if k not in chaves_ignorar)
            or "(apenas name)"
        )

        if osm_type == "node":
            tipo_legivel = "node (nó pontual)"
        elif osm_type == "way":
            tipo_legivel = f"way ({motivo_falha})"
        else:
            tipo_legivel = f"relation ({motivo_falha})"

        registros_nao_pol.append(
            {
                "osm_uid": osm_uid,
                "osm_type": osm_type,
                "tipo_detalhado": tipo_legivel,
                "motivo_falha_geom": motivo_falha,
                "name": nome,
                "tag_principal": tag_principal,
                "todas_tags": todas_tags_str,
            }
        )

        if osm_type == "node" and "lon" in el and "lat" in el:
            pt_wgs84 = Point(float(el["lon"]), float(el["lat"]))
            registros_nos.append(
                {
                    "osm_uid": osm_uid,
                    "name": nome,
                    "tag_principal": tag_principal,
                    "todas_tags": todas_tags_str,
                    "geometry": pt_wgs84,
                }
            )
        elif osm_type in ("way", "relation"):
            coords: list[tuple[float, float]] = []
            if osm_type == "way":
                coords = [
                    (float(pt["lon"]), float(pt["lat"]))
                    for pt in (el.get("geometry") or [])
                    if "lon" in pt and "lat" in pt
                ]
            else:
                for m in el.get("members") or []:
                    for pt in m.get("geometry") or []:
                        if "lon" in pt and "lat" in pt:
                            coords.append((float(pt["lon"]), float(pt["lat"])))
            geom_lin = (
                LineString(coords) if len(coords) >= 2 else (Point(coords[0]) if coords else None)
            )
            registros_vias_rel_abertas.append(
                {
                    "osm_uid": osm_uid,
                    "osm_type": osm_type,
                    "motivo_falha_geom": motivo_falha,
                    "name": nome,
                    "tag_principal": tag_principal,
                    "todas_tags": todas_tags_str,
                    "n_vertices": len(coords),
                    "geometry": geom_lin,
                }
            )

    df_nao_pol = pd.DataFrame(registros_nao_pol)
    df_quebra_tipo_tag = (
        df_nao_pol.groupby(["osm_type", "motivo_falha_geom", "tag_principal"], dropna=False)
        .size()
        .reset_index(name="n_elementos")
        .sort_values(["osm_type", "n_elementos", "tag_principal"], ascending=[True, False, True])
        .reset_index(drop=True)
    )
    df_quebra_tipo = (
        df_nao_pol.groupby(["osm_type", "motivo_falha_geom"], dropna=False)
        .size()
        .reset_index(name="n_elementos")
        .sort_values("n_elementos", ascending=False)
        .reset_index(drop=True)
    )

    gdf_nos = gpd.GeoDataFrame(registros_nos, geometry="geometry", crs=config.CRS_WEB).to_crs(
        config.CRS_METRICO
    )
    dentro_lista: list[bool] = []
    dist_lista: list[float] = []
    pol_uid_lista: list[str] = []
    pol_nome_lista: list[str] = []

    for _, row in gdf_nos.iterrows():
        pt = row.geometry
        if gdf_base_mantida.empty:
            dentro_lista.append(False)
            dist_lista.append(np.nan)
            pol_uid_lista.append("(nenhum)")
            pol_nome_lista.append("(nenhum)")
            continue
        dists = gdf_base_mantida.geometry.distance(pt)
        idx_min = int(dists.idxmin())
        d_min = float(dists.loc[idx_min])
        pol_prox = gdf_base_mantida.loc[idx_min]
        dentro = bool(pol_prox.geometry.intersects(pt))
        dentro_lista.append(dentro)
        dist_lista.append(round(d_min, 1))
        pol_uid_lista.append(str(pol_prox["osm_uid"]))
        pol_nome_lista.append(_nome_ou_padrao(pol_prox["name"]))

    gdf_nos["dentro_poligono_mantido"] = dentro_lista
    gdf_nos["dist_poligono_mantido_m"] = dist_lista
    gdf_nos["poligono_mais_proximo_uid"] = pol_uid_lista
    gdf_nos["poligono_mais_proximo_nome"] = pol_nome_lista

    df_nos_todos = (
        gdf_nos.drop(columns=["geometry"])
        .sort_values(
            ["tag_principal", "dentro_poligono_mantido", "dist_poligono_mantido_m"],
            ascending=[True, False, True],
        )
        .reset_index(drop=True)
    )

    df_resumo_nos_por_tag = (
        df_nos_todos.groupby("tag_principal", dropna=False)
        .agg(
            n_nos=("osm_uid", "count"),
            dentro_poligono_mantido=("dentro_poligono_mantido", lambda s: int(s.sum())),
            sozinhos_fora_poligono=("dentro_poligono_mantido", lambda s: int((~s).sum())),
        )
        .reset_index()
        .sort_values("n_nos", ascending=False)
        .reset_index(drop=True)
    )

    caminho_esp_abs = config.resolver_caminho(caminho_json_espacos)
    with caminho_esp_abs.open("r", encoding="utf-8") as f:
        dados_esp = json.load(f)
    nos_esp_rows: list[dict[str, Any]] = []
    for el in dados_esp.get("elements", []):
        if el.get("type") != "node":
            continue
        tags = el.get("tags") or {}
        pt_m = (
            gpd.GeoSeries([Point(float(el["lon"]), float(el["lat"]))], crs=config.CRS_WEB)
            .to_crs(config.CRS_METRICO)
            .iloc[0]
        )
        dists = gdf_base_mantida.geometry.distance(pt_m)
        idx_min = int(dists.idxmin())
        d_min = float(dists.loc[idx_min])
        pol_prox = gdf_base_mantida.loc[idx_min]
        nos_esp_rows.append(
            {
                "osm_uid": f"node/{el['id']}",
                "name": tags.get("name") or "(sem nome)",
                "tag_candidata": ", ".join(classificar_tags_candidatas(tags)),
                "todas_tags": ", ".join(f"{k}={v}" for k, v in sorted(tags.items())),
                "dentro_poligono_mantido": bool(pol_prox.geometry.intersects(pt_m)),
                "dist_poligono_mantido_m": round(d_min, 1),
                "poligono_mais_proximo_uid": str(pol_prox["osm_uid"]),
                "poligono_mais_proximo_nome": _nome_ou_padrao(pol_prox["name"]),
            }
        )
    df_nos_consulta_tags = pd.DataFrame(nos_esp_rows)

    df_vias_rel = pd.DataFrame(registros_vias_rel_abertas).drop(
        columns=["geometry"], errors="ignore"
    )

    return {
        "quebra_tipo": df_quebra_tipo,
        "quebra_tipo_tag": df_quebra_tipo_tag,
        "resumo_nos_por_tag": df_resumo_nos_por_tag,
        "nos_todos": df_nos_todos,
        "nos_consulta_tags": df_nos_consulta_tags,
        "vias_rel_abertas": df_vias_rel,
    }


def _nome_ou_padrao(valor: Any) -> str:
    """Devolve o nome ou '(sem nome)' quando ausente (None, NaN ou vazio); nunca 'nan'."""
    if valor is None or pd.isna(valor) or not str(valor).strip():
        return "(sem nome)"
    return str(valor).strip()


def _inicia_praca_ou_parque(nome: Any) -> bool:
    """Retorna True se o nome começa com 'Praça'/'Praca' ou 'Parque' (insensível a caixa)."""
    if nome is None or pd.isna(nome):
        return False
    primeira = str(nome).strip().lower().split(" ")[0]
    return primeira in ("praça", "praca", "parque")


def classificar_porte(area_m2: float) -> str:
    """Classifica o porte do espaço (convenção do trabalho): Local, de Bairro ou Parque."""
    for rotulo, (minimo, maximo) in config.PORTES_ESPACOS_M2.items():
        if minimo <= area_m2 < maximo:
            return rotulo
    msg = f"Área de {area_m2:.1f} m² abaixo do mínimo de {config.AREA_MINIMA_M2:.0f} m²"
    raise ValueError(msg)


def _rotulo_origem(origens: set[str]) -> str:
    """Converte o conjunto de origens de uma mancha em 'tag', 'regra' ou 'tag+regra'."""
    if origens == {"tag", "regra"}:
        return "tag+regra"
    return next(iter(origens))


def fundir_poligonos(gdf_pre_fusao: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Funde polígonos que se tocam ou se sobrepõem (union_all + explode) e agrega atributos.

    Espera as colunas: osm_uid, name, tag_principal, tinha_buraco, area_m2, origem e
    regra_inclusao, em CRS métrico. Cada mancha recebe n_poligonos_origem, osm_uids_origem,
    tags_origem, nome_maior_poligono_nomeado, tinha_buraco, origem_inclusao, regra_inclusao,
    area_m2 (recalculada após a fusão) e id_espaco (ordem decrescente de área).
    """
    crs = gdf_pre_fusao.crs
    uniao = gdf_pre_fusao.geometry.union_all()
    partes = gpd.GeoSeries([uniao], crs=crs).explode(index_parts=False).reset_index(drop=True)
    manchas = gpd.GeoDataFrame({"idx_mancha": range(len(partes))}, geometry=partes, crs=crs)
    manchas["area_m2"] = manchas.geometry.area

    base = gdf_pre_fusao.reset_index(drop=True)
    pontos = gpd.GeoDataFrame(
        base.drop(columns="geometry"),
        geometry=base.geometry.representative_point(),
        crs=crs,
    )
    juncao = gpd.sjoin(pontos, manchas[["idx_mancha", "geometry"]], how="left", predicate="within")
    if len(juncao) != len(pontos) or juncao["idx_mancha"].isna().any():
        msg = "Cada polígono de origem deve pertencer a exatamente uma mancha."
        raise ValueError(msg)

    registros: list[dict[str, Any]] = []
    for idx_mancha, grp in juncao.groupby("idx_mancha"):
        nomeados = grp[grp["name"].notna()]
        nome_maior = nomeados.loc[nomeados["area_m2"].idxmax(), "name"] if len(nomeados) else None
        registros.append(
            {
                "idx_mancha": int(idx_mancha),
                "n_poligonos_origem": len(grp),
                "osm_uids_origem": ", ".join(sorted(grp["osm_uid"])),
                "tags_origem": ", ".join(sorted(set(grp["tag_principal"]))),
                "nome_maior_poligono_nomeado": nome_maior,
                "tinha_buraco": bool(grp["tinha_buraco"].any()),
                "origem_inclusao": _rotulo_origem(set(grp["origem"])),
                "regra_inclusao": "+".join(sorted(set(grp["regra_inclusao"]), reverse=True)),
            }
        )
    manchas = manchas.merge(pd.DataFrame(registros), on="idx_mancha", how="left")
    manchas = manchas.sort_values("area_m2", ascending=False).reset_index(drop=True)
    manchas["id_espaco"] = np.arange(1, len(manchas) + 1)
    return manchas.drop(columns="idx_mancha")


_COLUNAS_DESCARTADOS = [
    "osm_uid",
    "etapa",
    "motivo",
    "unidade",
    "name",
    "tag_principal",
    "access",
    "area_m2",
    "n_poligonos_origem",
    "osm_uids_origem",
    "observacao",
    "geometry",
]


def _contagem_texto(serie: pd.Series) -> str:
    """Resume contagens de uma série categórica como 'a: 3; b: 1'."""
    contagens = serie.value_counts()
    return "; ".join(f"{k}: {int(v)}" for k, v in contagens.items())


def construir_inventario(
    df_elementos: pd.DataFrame,
    gdf_poligonos: gpd.GeoDataFrame,
    gdf_regra_incluidos: gpd.GeoDataFrame,
    gdf_regra_excluidos: gpd.GeoDataFrame,
    tags_mantidas: tuple[str, ...] = config.OSM_TAGS_MANTIDAS,
) -> dict[str, Any]:
    """Executa funil de filtragem, fusão, filtro de área, inventário e descartados.

    Retorna dicionário com o funil (DataFrame), polígonos pré-fusão, manchas, inventário
    (manchas >= 500 m²) e descartados com o respectivo motivo.
    """
    crs = gdf_poligonos.crs
    funil: list[dict[str, Any]] = []

    n_elementos = len(df_elementos)
    falhas = df_elementos.loc[~df_elementos["poligono_valido"], "motivo_falha_geom"].replace(
        {"no_pontual": "nó pontual (fora do inventário)"}
    )
    n_validos = len(gdf_poligonos)
    if n_validos != int(df_elementos["poligono_valido"].sum()):
        msg = "Polígonos válidos de df_elementos e gdf_poligonos divergem."
        raise ValueError(msg)
    funil.append(
        {
            "etapa": "1. Elementos da consulta por tag → polígonos válidos",
            "entrou": n_elementos,
            "saiu": n_validos,
            "motivo": _contagem_texto(falhas) or "-",
        }
    )

    mask_tag = gdf_poligonos["tag"].isin(tags_mantidas)
    fora_tag = gdf_poligonos.loc[~mask_tag]
    funil.append(
        {
            "etapa": "2. Polígonos válidos → tag no conjunto mantido",
            "entrou": n_validos,
            "saiu": int(mask_tag.sum()),
            "motivo": "tag fora do conjunto: " + (_contagem_texto(fora_tag["tag"]) or "-"),
        }
    )

    com_tag = gdf_poligonos.loc[mask_tag]
    mask_access = com_tag["access_restrito"]
    restritos = com_tag.loc[mask_access]
    tag_ok = com_tag.loc[~mask_access].copy()
    funil.append(
        {
            "etapa": "3. Tag mantida → sem access private/no",
            "entrou": len(com_tag),
            "saiu": len(tag_ok),
            "motivo": "access restrito: " + (_contagem_texto(restritos["access"]) or "-"),
        }
    )

    n_regra_inc = len(gdf_regra_incluidos)
    n_regra_exc = len(gdf_regra_excluidos)
    funil.append(
        {
            "etapa": "4. Consulta por nome: polígonos fora do conjunto → regra de inclusão",
            "entrou": n_regra_inc + n_regra_exc,
            "saiu": n_regra_inc,
            "motivo": "fora do conjunto: "
            + (_contagem_texto(gdf_regra_excluidos["tag_principal"]) or "-"),
        }
    )

    pre_tag = tag_ok.rename(columns={"tag": "tag_principal"})[
        ["osm_uid", "name", "tag_principal", "access", "tinha_buraco", "area_m2", "geometry"]
    ].copy()
    pre_tag["origem"] = "tag"
    pre_tag["regra_inclusao"] = "tag_padrao"
    pre_regra = gdf_regra_incluidos[
        ["osm_uid", "name", "tag_principal", "access", "tinha_buraco", "area_m2", "geometry"]
    ].copy()
    pre_regra["origem"] = "regra"
    pre_regra["regra_inclusao"] = "nome_praca_tag_alternativa"
    gdf_pre = gpd.GeoDataFrame(
        pd.concat([pre_tag, pre_regra], ignore_index=True), geometry="geometry", crs=crs
    )
    funil.append(
        {
            "etapa": "5. Polígonos mantidos por tag → polígonos antes da fusão",
            "entrou": len(pre_tag),
            "saiu": len(gdf_pre),
            "motivo": f"+{n_regra_inc} incluídos pela regra nome_praca_tag_alternativa",
        }
    )

    manchas = fundir_poligonos(gdf_pre)
    funil.append(
        {
            "etapa": "6. Fusão em manchas",
            "entrou": len(gdf_pre),
            "saiu": len(manchas),
            "motivo": "polígonos que se tocam ou se sobrepõem foram fundidos",
        }
    )

    mask_area = manchas["area_m2"] >= config.AREA_MINIMA_M2
    inventario = manchas.loc[mask_area].copy().reset_index(drop=True)
    inventario["porte"] = inventario["area_m2"].apply(classificar_porte)
    inventario["porte"] = pd.Categorical(
        inventario["porte"], categories=list(config.PORTES_ESPACOS_M2), ordered=True
    )
    abaixo = manchas.loc[~mask_area].copy()
    funil.append(
        {
            "etapa": "7. Manchas → manchas com área ≥ 500 m²",
            "entrou": len(manchas),
            "saiu": len(inventario),
            "motivo": f"área < {config.AREA_MINIMA_M2:.0f} m² pós-fusão: {len(abaixo)}",
        }
    )

    partes: list[gpd.GeoDataFrame] = []

    def _desc_poligonos(
        base: gpd.GeoDataFrame, etapa: str, motivos: pd.Series, obs: pd.Series
    ) -> gpd.GeoDataFrame:
        df = pd.DataFrame(
            {
                "osm_uid": base["osm_uid"].to_numpy(),
                "etapa": etapa,
                "motivo": motivos.to_numpy(),
                "unidade": "polígono",
                "name": base["name"].to_numpy(),
                "tag_principal": base["tag_principal"].to_numpy(),
                "access": base["access"].to_numpy(),
                "area_m2": base["area_m2"].to_numpy(),
                "n_poligonos_origem": 1,
                "osm_uids_origem": base["osm_uid"].to_numpy(),
                "observacao": obs.to_numpy(),
                "geometry": base.geometry.to_numpy(),
            }
        )
        return gpd.GeoDataFrame(df, geometry="geometry", crs=crs)

    if len(fora_tag):
        b = fora_tag.rename(columns={"tag": "tag_principal"})
        partes.append(
            _desc_poligonos(
                b,
                "tag",
                pd.Series("tag fora do conjunto", index=b.index),
                b["outras_tags"],
            )
        )
    if len(restritos):
        b = restritos.rename(columns={"tag": "tag_principal"})
        partes.append(
            _desc_poligonos(
                b,
                "access",
                "access restrito: " + b["access"].astype(str),
                b["outras_tags"],
            )
        )
    if n_regra_exc:
        b = gdf_regra_excluidos
        obs = "tags: " + b["todas_tags"].astype(str) + "; intersecta polígono mantido por tag: "
        obs = obs + b["intersepta_mantido"].map({True: "sim", False: "não"})
        partes.append(
            _desc_poligonos(
                b,
                "consulta_por_nome",
                "fora do conjunto: " + b["tag_principal"].astype(str),
                obs,
            )
        )
    if len(abaixo):
        df_area = pd.DataFrame(
            {
                "osm_uid": abaixo["osm_uids_origem"].to_numpy(),
                "etapa": "area_pos_fusao",
                "motivo": f"área < {config.AREA_MINIMA_M2:.0f} m² pós-fusão",
                "unidade": "mancha",
                "name": abaixo["nome_maior_poligono_nomeado"].to_numpy(),
                "tag_principal": abaixo["tags_origem"].to_numpy(),
                "access": None,
                "area_m2": abaixo["area_m2"].to_numpy(),
                "n_poligonos_origem": abaixo["n_poligonos_origem"].to_numpy(),
                "osm_uids_origem": abaixo["osm_uids_origem"].to_numpy(),
                "observacao": "mancha fundida abaixo do limiar",
                "geometry": abaixo.geometry.to_numpy(),
            }
        )
        partes.append(gpd.GeoDataFrame(df_area, geometry="geometry", crs=crs))

    descartados = gpd.GeoDataFrame(
        pd.concat(partes, ignore_index=True)[_COLUNAS_DESCARTADOS],
        geometry="geometry",
        crs=crs,
    )

    por_tag = (
        gdf_pre.groupby(["origem", "tag_principal"]).size().rename("n_poligonos").reset_index()
    )
    faltantes = [
        {"origem": "tag", "tag_principal": t, "n_poligonos": 0}
        for t in tags_mantidas
        if t not in set(por_tag.loc[por_tag["origem"] == "tag", "tag_principal"])
    ]
    if faltantes:
        por_tag = pd.concat([por_tag, pd.DataFrame(faltantes)], ignore_index=True)
    por_tag = por_tag.sort_values(["origem", "n_poligonos"], ascending=[False, False])

    return {
        "funil": pd.DataFrame(funil),
        "gdf_pre_fusao": gdf_pre,
        "gdf_manchas": manchas,
        "gdf_inventario": inventario,
        "gdf_descartados": descartados,
        "poligonos_por_tag": por_tag.reset_index(drop=True),
    }


def classificar_leitura_candidato(tags: dict[str, Any]) -> str:
    """Classifica a leitura do candidato não poligonal segundo a tag `place`.

    Retorna 'rótulo de bairro (place=suburb)', 'indefinido (place=locality)' ou
    'possível espaço sem polígono'.
    """
    place_val = str(tags.get("place", "")).strip()
    if place_val == "suburb":
        return "rótulo de bairro (place=suburb)"
    if place_val == "locality":
        return "indefinido (place=locality)"
    return "possível espaço sem polígono"


def montar_candidatos_nao_poligonais(
    caminho_json_nomes: Path | str,
    gdf_inventario: gpd.GeoDataFrame,
    caminho_json_espacos: Path | str = config.RAW_DIR / config.OSM_ESPACOS_RAW_FILENAME,
    uids_5_nos: tuple[str, ...] = (
        "node/4721443497",
        "node/4900605089",
        "node/6786266513",
        "node/7065006431",
        "node/7151545874",
    ),
) -> dict[str, Any]:
    """Monta a camada de candidatos sem polígono das consultas por tag e por nome.

    Inclui nós e vias fora das manchas do inventário, com distância em metros (EPSG:31985)
    até a borda mais próxima, além da conferência dos nós informados em `uids_5_nos`.
    """
    caminho_nomes_abs = config.resolver_caminho(caminho_json_nomes)
    with caminho_nomes_abs.open("r", encoding="utf-8") as f:
        dados_nomes = json.load(f)

    caminho_esp_abs = config.resolver_caminho(caminho_json_espacos)
    with caminho_esp_abs.open("r", encoding="utf-8") as f:
        dados_espacos = json.load(f)

    registros: list[dict[str, Any]] = []
    vistos_uids: set[str] = set()

    for el in dados_nomes.get("elements", []):
        geom_pol, _, _ = construir_poligono_elemento_osm(el)
        if geom_pol is not None:
            continue
        osm_type = str(el.get("type", ""))
        uid = f"{osm_type}/{int(el.get('id', 0))}"
        tags = el.get("tags") or {}
        nome = str(tags.get("name", "")).strip() or None
        chaves_ignorar = {"name"}
        tags_str = ", ".join(f"{k}={v}" for k, v in sorted(tags.items()) if k not in chaves_ignorar)

        if osm_type == "node" and "lon" in el and "lat" in el:
            vistos_uids.add(uid)
            registros.append(
                {
                    "osm_uid": uid,
                    "osm_type": osm_type,
                    "tipo_geometria": "ponto",
                    "name": nome,
                    "consulta_origem": "nome",
                    "leitura": classificar_leitura_candidato(tags),
                    "motivo": "nó pontual, sem área",
                    "tags_relevantes": tags_str or "(apenas name)",
                    "geometry": Point(float(el["lon"]), float(el["lat"])),
                }
            )
        elif (
            osm_type == "way"
            and tags.get("highway") == "pedestrian"
            and _inicia_praca_ou_parque(nome)
        ):
            coords = [
                (float(p["lon"]), float(p["lat"]))
                for p in (el.get("geometry") or [])
                if "lon" in p and "lat" in p
            ]
            if len(coords) >= 2:
                vistos_uids.add(uid)
                registros.append(
                    {
                        "osm_uid": uid,
                        "osm_type": osm_type,
                        "tipo_geometria": "linha",
                        "name": nome,
                        "consulta_origem": "nome",
                        "leitura": classificar_leitura_candidato(tags),
                        "motivo": "via aberta, sem área",
                        "tags_relevantes": tags_str or "(apenas name)",
                        "geometry": LineString(coords),
                    }
                )

    for el in dados_espacos.get("elements", []):
        if el.get("type") != "node":
            continue
        uid = f"node/{int(el.get('id', 0))}"
        if uid in vistos_uids:
            continue
        vistos_uids.add(uid)
        tags = el.get("tags") or {}
        nome = str(tags.get("name", "")).strip() or None
        chaves_ignorar = {"name"}
        tags_str = ", ".join(f"{k}={v}" for k, v in sorted(tags.items()) if k not in chaves_ignorar)
        registros.append(
            {
                "osm_uid": uid,
                "osm_type": "node",
                "tipo_geometria": "ponto",
                "name": nome,
                "consulta_origem": "tag",
                "leitura": classificar_leitura_candidato(tags),
                "motivo": "nó pontual, sem área",
                "tags_relevantes": tags_str or "(apenas name)",
                "geometry": Point(float(el["lon"]), float(el["lat"])),
            }
        )

    gdf_todos = gpd.GeoDataFrame(registros, geometry="geometry", crs=config.CRS_WEB).to_crs(
        config.CRS_METRICO
    )

    dists_lista: list[float] = []
    dentro_lista: list[bool] = []
    id_prox_lista: list[int] = []
    nome_prox_lista: list[str] = []

    for geom in gdf_todos.geometry:
        d = gdf_inventario.geometry.distance(geom)
        idx_min = d.idxmin()
        pol_prox = gdf_inventario.loc[idx_min]
        dentro = bool(pol_prox.geometry.intersects(geom))
        dist_m = 0.0 if dentro else round(float(d.loc[idx_min]), 1)
        dentro_lista.append(dentro)
        dists_lista.append(dist_m)
        id_prox_lista.append(int(pol_prox["id_espaco"]))
        nome_prox_lista.append(_nome_ou_padrao(pol_prox["nome_maior_poligono_nomeado"]))

    gdf_todos["dentro_mancha_final"] = dentro_lista
    gdf_todos["dist_espaco_mais_proximo_m"] = dists_lista
    gdf_todos["id_espaco_mais_proximo"] = id_prox_lista
    gdf_todos["nome_espaco_mais_proximo"] = nome_prox_lista

    mask_5 = gdf_todos["osm_uid"].isin(uids_5_nos)
    sub_5 = gdf_todos.loc[mask_5].copy()
    sub_5["dentro_mancha_final_str"] = sub_5["dentro_mancha_final"].map({True: "sim", False: "não"})
    df_check_5_nos = (
        sub_5[
            [
                "osm_uid",
                "name",
                "dentro_mancha_final_str",
                "dist_espaco_mais_proximo_m",
                "id_espaco_mais_proximo",
                "nome_espaco_mais_proximo",
            ]
        ]
        .rename(columns={"dentro_mancha_final_str": "dentro_mancha_final"})
        .sort_values(["dentro_mancha_final", "osm_uid"], ascending=[False, True])
        .reset_index(drop=True)
    )

    gdf_candidatos = gdf_todos.loc[~gdf_todos["dentro_mancha_final"]].copy().reset_index(drop=True)

    colunas = [
        "osm_uid",
        "osm_type",
        "tipo_geometria",
        "consulta_origem",
        "leitura",
        "name",
        "tags_relevantes",
        "motivo",
        "dist_espaco_mais_proximo_m",
        "id_espaco_mais_proximo",
        "nome_espaco_mais_proximo",
        "geometry",
    ]

    gdf_nos = (
        gdf_candidatos.loc[gdf_candidatos["tipo_geometria"] == "ponto", colunas]
        .sort_values("dist_espaco_mais_proximo_m")
        .reset_index(drop=True)
    )
    gdf_vias = (
        gdf_candidatos.loc[gdf_candidatos["tipo_geometria"] == "linha", colunas]
        .sort_values("dist_espaco_mais_proximo_m")
        .reset_index(drop=True)
    )

    cols_tabela = [
        "osm_uid",
        "name",
        "tipo_geometria",
        "consulta_origem",
        "leitura",
        "dist_espaco_mais_proximo_m",
        "id_espaco_mais_proximo",
        "nome_espaco_mais_proximo",
    ]
    tab_completa = (
        pd.concat([gdf_nos[cols_tabela], gdf_vias[cols_tabela]], ignore_index=True)
        .rename(columns={"osm_uid": "id", "name": "nome", "tipo_geometria": "geometria"})
        .sort_values(["geometria", "dist_espaco_mais_proximo_m"])
        .reset_index(drop=True)
    )

    vias_tocam_rows: list[dict[str, Any]] = []
    mask_linhas = gdf_todos["tipo_geometria"] == "linha"
    for _, r_linha in gdf_todos.loc[mask_linhas].iterrows():
        id_prox = int(r_linha["id_espaco_mais_proximo"])
        pol_prox = gdf_inventario.loc[gdf_inventario["id_espaco"] == id_prox].iloc[0]
        inter = pol_prox.geometry.intersection(r_linha.geometry)
        vias_tocam_rows.append(
            {
                "osm_uid": r_linha["osm_uid"],
                "nome": r_linha["name"],
                "id_espaco": id_prox,
                "nome_mancha": r_linha["nome_espaco_mais_proximo"],
                "comprimento_sobreposto_m": round(float(inter.length), 1),
                "distancia_m": r_linha["dist_espaco_mais_proximo_m"],
            }
        )
    df_vias_tocam = (
        pd.DataFrame(vias_tocam_rows).sort_values("osm_uid").reset_index(drop=True)
        if vias_tocam_rows
        else pd.DataFrame(
            columns=[
                "osm_uid",
                "nome",
                "id_espaco",
                "nome_mancha",
                "comprimento_sobreposto_m",
                "distancia_m",
            ]
        )
    )

    return {
        "nos": gdf_nos,
        "vias": gdf_vias,
        "vias_que_tocam_inventario": df_vias_tocam,
        "tabela_completa": tab_completa,
        "conferencia_5_nos": df_check_5_nos,
    }


def gravar_gpkg(layers: dict[str, gpd.GeoDataFrame], destino: Path | str) -> str:
    """Grava uma ou mais layers em um GeoPackage (sobrescrevendo) e devolve o caminho relativo."""
    destino_abs = config.resolver_caminho(destino)
    destino_abs.parent.mkdir(parents=True, exist_ok=True)
    destino_abs.unlink(missing_ok=True)
    for nome_layer, gdf in layers.items():
        gdf.to_file(destino_abs, layer=nome_layer, driver="GPKG")
    return config.caminho_relativo(destino_abs)
