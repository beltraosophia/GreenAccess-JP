"""Exportação de camadas GeoJSON e tabelas JSON para o WebGIS em docs/data/."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box, mapping

from greenaccess_jp import (
    cenarios_estrutura,
    censo,
    config,
    equipamentos,
    indicadores,
    proximidade,
    renda,
)

FAIXAS_VALIDAS = ("ate_400", "400_800", "acima_800")

MAPA_CLASSE_RENDA = {
    f"{renda.ROTULO_RENDA_ABAIXO}{renda.SEPARADOR_CLASSE}{renda.ROTULO_DIST_ACIMA_800}": (
        "abaixo_mediana_acima_800"
    ),
    f"{renda.ROTULO_RENDA_ABAIXO}{renda.SEPARADOR_CLASSE}{renda.ROTULO_DIST_ATE_800}": (
        "abaixo_mediana_ate_800"
    ),
    f"{renda.ROTULO_RENDA_ACIMA}{renda.SEPARADOR_CLASSE}{renda.ROTULO_DIST_ACIMA_800}": (
        "mediana_ou_acima_acima_800"
    ),
    f"{renda.ROTULO_RENDA_ACIMA}{renda.SEPARADOR_CLASSE}{renda.ROTULO_DIST_ATE_800}": (
        "mediana_ou_acima_ate_800"
    ),
}

MAPA_RECORTES = {
    indicadores.ROTULO_TOTAL: "total",
    indicadores.ROTULO_0_14: "idade_0_14",
    indicadores.ROTULO_60_MAIS: "idade_60_mais",
    indicadores.ROTULO_FCU: "fcu",
    indicadores.ROTULO_DEMAIS: "demais_setores_urbanos",
}

MAPA_COBERTURA_RENDA = {
    renda.ROTULO_BASE_RENDA: "base_renda",
    renda.ROTULO_SIGILO_RENDA: "sigilo_renda",
    renda.ROTULO_SEM_MORADORES: "sem_moradores",
}

MAPA_LEITURAS_EQUIPAMENTOS = {
    "A": "todos_os_espacos",
    "B": "ao_menos_1_tipo",
    "C": "dois_ou_mais_tipos",
}

COLUNAS_PONTOS_SETORES = (
    "cd_setor",
    "bairro",
    "pessoas",
    "fcu",
    "faixa",
    "distancia_m",
    "quintil",
    "classe_renda",
    "faixa_b",
    "distancia_b_m",
    "faixa_c",
    "distancia_c_m",
    "pessoas_0_14",
    "pessoas_60_mais",
)

COLUNAS_CONTORNO_FCU = ("cd_setor", "bairro")

COLUNAS_ESPACOS = (
    "id",
    "nome",
    "area_m2",
    "faixa_area",
    "infantil",
    "esporte",
    "permanencia",
    "iluminacao",
    "tipos",
)

_COLUNAS_RENDA_REUNIAO = (
    "CD_SETOR",
    "NM_BAIRRO",
    "pop_total",
    "sem_moradores",
    "is_fcu",
    "faixa_distancia",
    "dist_min_m",
    "x_ponto",
    "y_ponto",
    "pop_0_14",
    "sigilo_0_14",
    "pop_60_mais",
    "sigilo_60_mais",
    "renda_media_resp",
    "sigilo_renda",
    "quintil_renda",
    "classe_renda_distancia",
)

_COLUNAS_ESTRUTURADOS_EXTRAS = (
    config.COL_DIST_CENARIO_B,
    config.COL_FAIXA_CENARIO_B,
    config.COL_DIST_CENARIO_C,
    config.COL_FAIXA_CENARIO_C,
)

_PADRAO_DRIVE_WINDOWS = re.compile(r"^[A-Za-z]:[\\/]")


def rotulo_faixa_area(lim_inf: float, lim_sup: float) -> str:
    """Formata o rótulo textual de uma faixa de área em m².

    Retorna texto no padrão brasileiro com unidades em m².
    Levanta ValueError se os limites forem inválidos ou inconsistentes.
    """
    if math.isnan(lim_inf) or math.isnan(lim_sup) or lim_inf < 0.0 or lim_sup <= lim_inf:
        raise ValueError(f"Limites de área inválidos: [{lim_inf}, {lim_sup}).")
    fbr = proximidade.formatar_numero_br
    if math.isinf(lim_sup):
        return f"{fbr(lim_inf, 0)} m² ou mais"
    return f"{fbr(lim_inf, 0)} a menos de {fbr(lim_sup, 0)} m²"


def classificar_faixa_area(area_m2: float) -> str:
    """Classifica uma área em m² no rótulo da faixa correspondente de config.

    Retorna o rótulo textual da faixa de área.
    Levanta ValueError se a área não for finita ou estiver fora dos intervalos.
    """
    valor = float(area_m2)
    if not math.isfinite(valor):
        raise ValueError(f"Área em m² deve ser finita: {area_m2}.")
    for lim_inf, lim_sup in config.PORTES_ESPACOS_M2.values():
        if lim_inf <= valor < lim_sup:
            return rotulo_faixa_area(lim_inf, lim_sup)
    raise ValueError(f"Área fora das faixas configuradas: {area_m2} m².")


def _validar_colunas(df: pd.DataFrame, colunas: tuple[str, ...], nome_origem: str) -> None:
    ausentes = [col for col in colunas if col not in df.columns]
    if ausentes:
        raise KeyError(f"Colunas ausentes em {nome_origem}: {ausentes}.")


def _normalizar_cd_setor(serie: pd.Series, nome_origem: str) -> pd.Series:
    if serie.isna().any():
        raise ValueError(f"Coluna 'CD_SETOR' contém nulos em {nome_origem}.")
    limpa = serie.astype(str).str.strip()
    if (limpa == "").any():
        raise ValueError(f"Coluna 'CD_SETOR' contém vazios em {nome_origem}.")
    if limpa.duplicated().any():
        raise ValueError(f"Coluna 'CD_SETOR' contém duplicatas em {nome_origem}.")
    return limpa


def _series_iguais_texto(s1: pd.Series, s2: pd.Series) -> bool:
    if not np.array_equal(s1.isna().to_numpy(), s2.isna().to_numpy()):
        return False
    a1 = s1.fillna("").astype(str).str.strip().to_numpy()
    a2 = s2.fillna("").astype(str).str.strip().to_numpy()
    return bool(np.array_equal(a1, a2))


def _series_iguais_numericas(s1: pd.Series, s2: pd.Series, tol: float = 0.0) -> bool:
    a1 = pd.to_numeric(s1, errors="raise").to_numpy(dtype=float)
    a2 = pd.to_numeric(s2, errors="raise").to_numpy(dtype=float)
    return bool(np.allclose(a1, a2, rtol=0.0, atol=tol, equal_nan=True))


def reunir_setores_para_site(
    gdf_renda: gpd.GeoDataFrame,
    gdf_estruturados: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Reúne colunas das camadas de renda e estruturados por CD_SETOR sem duplicar comuns.

    Retorna GeoDataFrame no CRS da camada de renda com as colunas necessárias ao site.
    Levanta KeyError para colunas ausentes e ValueError para divergências ou CRS distinto.
    """
    _validar_colunas(gdf_renda, (*_COLUNAS_RENDA_REUNIAO, "geometry"), "gdf_renda")
    _validar_colunas(
        gdf_estruturados,
        ("CD_SETOR", "pop_total", "faixa_distancia", "dist_min_m", *_COLUNAS_ESTRUTURADOS_EXTRAS),
        "gdf_estruturados",
    )
    if (
        gdf_renda.crs is not None
        and gdf_estruturados.crs is not None
        and gdf_renda.crs != gdf_estruturados.crs
    ):
        raise ValueError("As camadas de renda e estruturados devem compartilhar o mesmo CRS.")

    cd_renda = _normalizar_cd_setor(gdf_renda["CD_SETOR"], "gdf_renda")
    cd_estrut = _normalizar_cd_setor(gdf_estruturados["CD_SETOR"], "gdf_estruturados")

    set_renda = set(cd_renda)
    set_estrut = set(cd_estrut)
    if set_renda != set_estrut:
        faltantes = sorted(set_renda - set_estrut)[:5]
        extras = sorted(set_estrut - set_renda)[:5]
        raise ValueError(
            f"Conjunto de CD_SETOR difere entre as camadas (faltantes={faltantes}, "
            f"excedentes={extras})."
        )

    base = gdf_renda[[*_COLUNAS_RENDA_REUNIAO, "geometry"]].copy()
    base["CD_SETOR"] = cd_renda

    alinhado = gdf_estruturados.copy()
    alinhado["CD_SETOR"] = cd_estrut
    alinhado = alinhado.set_index("CD_SETOR").loc[cd_renda].reset_index()

    if not _series_iguais_numericas(base["pop_total"], alinhado["pop_total"], tol=0.0):
        raise ValueError("Coluna 'pop_total' diverge entre gdf_renda e gdf_estruturados.")
    if not _series_iguais_texto(base["faixa_distancia"], alinhado["faixa_distancia"]):
        raise ValueError("Coluna 'faixa_distancia' diverge entre gdf_renda e gdf_estruturados.")
    if not _series_iguais_numericas(base["dist_min_m"], alinhado["dist_min_m"], tol=1e-9):
        raise ValueError("Coluna 'dist_min_m' diverge entre gdf_renda e gdf_estruturados.")

    for col in _COLUNAS_ESTRUTURADOS_EXTRAS:
        base[col] = alinhado[col].to_numpy()

    return gpd.GeoDataFrame(base, geometry="geometry", crs=gdf_renda.crs).reset_index(drop=True)


def _limpar_bairro(serie: pd.Series) -> pd.Series:
    limpa = censo.limpar_texto_opcional(serie, valor_padrao=config.BAIRRO_NULO_ROTULO)
    return limpa.astype(str)


def _validar_faixas(serie: pd.Series, nome_col: str) -> list[str]:
    if serie.isna().any():
        raise ValueError(f"Coluna '{nome_col}' não pode conter nulos nos setores com moradores.")
    valores = serie.astype(str).str.strip().tolist()
    desconhecidos = sorted({v for v in valores if v not in FAIXAS_VALIDAS})
    if desconhecidos:
        raise ValueError(f"Valores inválidos em '{nome_col}': {desconhecidos}.")
    return valores


def _arredondar_distancias(serie: pd.Series, nome_col: str) -> list[float]:
    if serie.isna().any():
        raise ValueError(f"Coluna '{nome_col}' não pode conter nulos nos setores com moradores.")
    arr = pd.to_numeric(serie, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(arr).all() or (arr < 0.0).any():
        raise ValueError(f"Coluna '{nome_col}' contém distâncias inválidas em metros.")
    casas = int(config.CASAS_DECIMAIS_DISTANCIA_M)
    return [round(float(v), casas) + 0.0 for v in arr]


def _converter_quintil(serie: pd.Series) -> pd.Series:
    valores: list[int | None] = []
    for raw in serie.tolist():
        if pd.isna(raw):
            valores.append(None)
            continue
        val_float = float(raw)
        if not math.isfinite(val_float) or not val_float.is_integer():
            raise ValueError(f"Valor de quintil não inteiro: {raw}.")
        val_int = int(val_float)
        if not 1 <= val_int <= config.N_QUINTIS_RENDA:
            raise ValueError(f"Quintil fora do intervalo 1..{config.N_QUINTIS_RENDA}: {val_int}.")
        valores.append(val_int)
    return pd.Series(valores, dtype=object)


def _converter_classe_renda(serie: pd.Series) -> pd.Series:
    valores: list[str | None] = []
    for raw in serie.tolist():
        if pd.isna(raw):
            valores.append(None)
            continue
        texto = str(raw).strip()
        if texto not in MAPA_CLASSE_RENDA:
            raise ValueError(f"Classe de renda desconhecida: '{texto}'.")
        valores.append(MAPA_CLASSE_RENDA[texto])
    return pd.Series(valores, dtype=object)


def _converter_contagem_com_sigilo(
    serie_valor: pd.Series,
    serie_sigilo: pd.Series,
    nome_valor: str,
    nome_sigilo: str,
) -> pd.Series:
    if serie_sigilo.isna().any():
        raise ValueError(f"Coluna '{nome_sigilo}' não pode conter valores nulos.")
    valores: list[int | None] = []
    for raw_val, raw_sig in zip(serie_valor.tolist(), serie_sigilo.tolist(), strict=True):
        if bool(raw_sig):
            valores.append(None)
            continue
        if pd.isna(raw_val):
            raise ValueError(f"Coluna '{nome_valor}' nula sem flag '{nome_sigilo}'.")
        val_float = float(raw_val)
        if not math.isfinite(val_float) or val_float < 0.0:
            raise ValueError(f"Valor inválido em '{nome_valor}': {raw_val}.")
        valores.append(int(round(val_float)))
    return pd.Series(valores, dtype=object)


def montar_pontos_setores(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Constrói camada pontual dos setores com moradores em WGS 84 para o WebGIS.

    Retorna GeoDataFrame em EPSG:4326 ordenado por pessoas decrescente e cd_setor.
    Levanta KeyError para colunas ausentes e ValueError para nulos ou valores inválidos.
    """
    colunas_req = (
        "CD_SETOR",
        "NM_BAIRRO",
        "pop_total",
        "sem_moradores",
        "is_fcu",
        "faixa_distancia",
        "dist_min_m",
        "quintil_renda",
        "classe_renda_distancia",
        config.COL_FAIXA_CENARIO_B,
        config.COL_DIST_CENARIO_B,
        config.COL_FAIXA_CENARIO_C,
        config.COL_DIST_CENARIO_C,
        "x_ponto",
        "y_ponto",
        "pop_0_14",
        "sigilo_0_14",
        "pop_60_mais",
        "sigilo_60_mais",
    )
    _validar_colunas(gdf, colunas_req, "gdf")
    for col_flag in ("sem_moradores", "is_fcu"):
        if gdf[col_flag].isna().any():
            raise ValueError(f"Coluna '{col_flag}' não pode conter valores nulos.")

    com = gdf.loc[~gdf["sem_moradores"].astype(bool)].copy()
    if len(com) == 0:
        raise ValueError("Nenhum setor com moradores disponível para montagem dos pontos.")

    cd_setor = _normalizar_cd_setor(com["CD_SETOR"], "setores_com_moradores")
    if com["pop_total"].isna().any():
        raise ValueError("Coluna 'pop_total' contém valores nulos.")
    pop_arr = pd.to_numeric(com["pop_total"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(pop_arr).all() or (pop_arr <= 0.0).any():
        raise ValueError("Setores com moradores devem ter 'pop_total' positivo e finito.")

    x_arr = pd.to_numeric(com["x_ponto"], errors="raise").to_numpy(dtype=float)
    y_arr = pd.to_numeric(com["y_ponto"], errors="raise").to_numpy(dtype=float)
    if not (np.isfinite(x_arr).all() and np.isfinite(y_arr).all()):
        raise ValueError("Coordenadas 'x_ponto'/'y_ponto' contêm valores inválidos.")

    dados = {
        "cd_setor": cd_setor.to_numpy(),
        "bairro": _limpar_bairro(com["NM_BAIRRO"]).to_numpy(),
        "pessoas": np.round(pop_arr).astype("int64"),
        "fcu": com["is_fcu"].astype(bool).to_numpy(),
        "faixa": _validar_faixas(com["faixa_distancia"], "faixa_distancia"),
        "distancia_m": _arredondar_distancias(com["dist_min_m"], "dist_min_m"),
        "quintil": _converter_quintil(com["quintil_renda"]),
        "classe_renda": _converter_classe_renda(com["classe_renda_distancia"]),
        "faixa_b": _validar_faixas(com[config.COL_FAIXA_CENARIO_B], config.COL_FAIXA_CENARIO_B),
        "distancia_b_m": _arredondar_distancias(
            com[config.COL_DIST_CENARIO_B], config.COL_DIST_CENARIO_B
        ),
        "faixa_c": _validar_faixas(com[config.COL_FAIXA_CENARIO_C], config.COL_FAIXA_CENARIO_C),
        "distancia_c_m": _arredondar_distancias(
            com[config.COL_DIST_CENARIO_C], config.COL_DIST_CENARIO_C
        ),
        "pessoas_0_14": _converter_contagem_com_sigilo(
            com["pop_0_14"], com["sigilo_0_14"], "pop_0_14", "sigilo_0_14"
        ),
        "pessoas_60_mais": _converter_contagem_com_sigilo(
            com["pop_60_mais"], com["sigilo_60_mais"], "pop_60_mais", "sigilo_60_mais"
        ),
    }
    geom_metrico = gpd.points_from_xy(x_arr, y_arr, crs=config.CRS_METRICO)
    pontos = gpd.GeoDataFrame(dados, geometry=geom_metrico, crs=config.CRS_METRICO)
    pontos = pontos.sort_values(
        by=["pessoas", "cd_setor"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    return pontos.to_crs(config.CRS_WEB)


def _validar_geometrias_poligonais(gdf: gpd.GeoDataFrame, nome: str) -> None:
    if gdf.geometry.isna().any() or gdf.geometry.is_empty.any():
        raise ValueError(f"Geometria nula ou vazia em {nome}.")
    if not gdf.geometry.is_valid.all():
        raise ValueError(f"Geometria inválida em {nome}.")
    tipos = set(gdf.geometry.geom_type)
    if not tipos.issubset({"Polygon", "MultiPolygon"}):
        raise ValueError(f"Geometrias de {nome} devem ser poligonais (obtido {sorted(tipos)}).")


def montar_contorno_fcu(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Simplifica e reprojeta os polígonos das FCU com moradores para WGS 84.

    Retorna GeoDataFrame em EPSG:4326 com colunas cd_setor e bairro.
    Levanta KeyError para colunas ausentes e ValueError para CRS ou geometria inválida.
    """
    _validar_colunas(gdf, ("CD_SETOR", "NM_BAIRRO", "is_fcu", "sem_moradores", "geometry"), "gdf")
    if gdf.crs is None:
        raise ValueError("GeoDataFrame de setores deve possuir CRS definido.")
    for col_flag in ("is_fcu", "sem_moradores"):
        if gdf[col_flag].isna().any():
            raise ValueError(f"Coluna '{col_flag}' não pode conter valores nulos.")

    gdf_metrico = gdf if str(gdf.crs) == config.CRS_METRICO else gdf.to_crs(config.CRS_METRICO)
    mask = gdf_metrico["is_fcu"].astype(bool) & ~gdf_metrico["sem_moradores"].astype(bool)
    fcu = gdf_metrico.loc[mask].copy()
    if len(fcu) == 0:
        raise ValueError("Nenhum setor de FCU com moradores encontrado.")

    cd_setor = _normalizar_cd_setor(fcu["CD_SETOR"], "contorno_fcu")
    geoms_simp = fcu.geometry.simplify(
        config.TOLERANCIA_SIMPLIFICACAO_FCU_M,
        preserve_topology=True,
    )
    saida = gpd.GeoDataFrame(
        {
            "cd_setor": cd_setor.to_numpy(),
            "bairro": _limpar_bairro(fcu["NM_BAIRRO"]).to_numpy(),
        },
        geometry=geoms_simp.to_numpy(),
        crs=config.CRS_METRICO,
    )
    _validar_geometrias_poligonais(saida, "contorno_fcu (métrico)")
    saida_web = saida.to_crs(config.CRS_WEB)
    _validar_geometrias_poligonais(saida_web, "contorno_fcu (WGS84)")
    return saida_web.sort_values(by="cd_setor", kind="mergesort").reset_index(drop=True)


def montar_espacos(gdf_espacos: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Simplifica e reprojeta os polígonos das praças e parques mapeados para WGS 84.

    Retorna GeoDataFrame em EPSG:4326 com área em m², faixa de área e equipamentos.
    Levanta KeyError para colunas ausentes e ValueError para CRS ou geometria inválida.
    """
    colunas_req = (
        "id_espaco",
        "area_m2",
        "nome_maior_poligono_nomeado",
        "tem_infantil",
        "tem_esporte",
        "tem_permanencia",
        "tem_iluminacao",
        config.COL_SCORE_ESTRUTURA,
        "geometry",
    )
    _validar_colunas(gdf_espacos, colunas_req, "gdf_espacos")
    if gdf_espacos.crs is None:
        raise ValueError("GeoDataFrame de espaços deve possuir CRS definido.")
    if len(gdf_espacos) == 0:
        raise ValueError("GeoDataFrame de espaços está vazio.")

    if gdf_espacos["id_espaco"].isna().any() or gdf_espacos["id_espaco"].duplicated().any():
        raise ValueError("Identificadores nulos ou duplicados em 'id_espaco'.")

    gdf_metrico = (
        gdf_espacos
        if str(gdf_espacos.crs) == config.CRS_METRICO
        else gdf_espacos.to_crs(config.CRS_METRICO)
    )

    areas_orig = pd.to_numeric(gdf_metrico["area_m2"], errors="raise").to_numpy(dtype=float)
    faixas_area = [classificar_faixa_area(a) for a in areas_orig]

    nomes = censo.limpar_texto_opcional(
        gdf_metrico["nome_maior_poligono_nomeado"],
        valor_padrao=None,
    )
    nomes_obj = pd.Series(
        [None if pd.isna(v) else str(v) for v in nomes.tolist()],
        dtype=object,
    )

    for col_bool in ("tem_infantil", "tem_esporte", "tem_permanencia", "tem_iluminacao"):
        if gdf_metrico[col_bool].isna().any():
            raise ValueError(f"Coluna '{col_bool}' não pode conter nulos.")

    tipos_arr = pd.to_numeric(
        gdf_metrico[config.COL_SCORE_ESTRUTURA], errors="raise"
    ).to_numpy(dtype="int64")
    n_tipos_max = len(config.CATEGORIAS_EQUIPAMENTOS)
    if ((tipos_arr < 0) | (tipos_arr > n_tipos_max)).any():
        raise ValueError(f"Contagem de tipos fora do intervalo 0..{n_tipos_max}.")

    geoms_simp = gdf_metrico.geometry.simplify(
        config.TOLERANCIA_SIMPLIFICACAO_ESPACOS_M,
        preserve_topology=True,
    )

    dados = {
        "id": pd.to_numeric(gdf_metrico["id_espaco"], errors="raise").to_numpy(dtype="int64"),
        "nome": nomes_obj,
        "area_m2": np.round(areas_orig).astype("int64"),
        "faixa_area": faixas_area,
        "infantil": gdf_metrico["tem_infantil"].astype(bool).to_numpy(),
        "esporte": gdf_metrico["tem_esporte"].astype(bool).to_numpy(),
        "permanencia": gdf_metrico["tem_permanencia"].astype(bool).to_numpy(),
        "iluminacao": gdf_metrico["tem_iluminacao"].astype(bool).to_numpy(),
        "tipos": tipos_arr,
    }
    saida = gpd.GeoDataFrame(dados, geometry=geoms_simp.to_numpy(), crs=config.CRS_METRICO)
    _validar_geometrias_poligonais(saida, "espacos (métrico)")
    saida_web = saida.to_crs(config.CRS_WEB)
    _validar_geometrias_poligonais(saida_web, "espacos (WGS84)")
    return saida_web.sort_values(by="id", kind="mergesort").reset_index(drop=True)


def ler_malha_municipio(
    caminho_malha: Path | str = config.RAW_DIR / config.IBGE_MALHA_PB_FILENAME,
    cd_mun: str = config.CD_MUN_JP,
) -> gpd.GeoDataFrame:
    """Lê todos os setores censitários do município na malha bruta em EPSG:31985.

    Retorna GeoDataFrame em metros (EPSG:31985).
    Levanta FileNotFoundError se o arquivo faltar e ValueError se nenhum setor for filtrado.
    """
    gdf_pb = censo.carregar_malha_pb(caminho_malha)
    alvo = str(cd_mun).strip()
    gdf_mun = gdf_pb.loc[gdf_pb["CD_MUN"] == alvo].copy()
    if len(gdf_mun) == 0:
        raise ValueError(f"Nenhum setor encontrado para o município '{alvo}'.")
    return gdf_mun.to_crs(config.CRS_METRICO).reset_index(drop=True)


def montar_limite_municipal(gdf_malha_municipio: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Une os setores do município, simplifica o contorno e reprojeta para WGS 84.

    Retorna GeoDataFrame com uma feição poligonal em EPSG:4326.
    Levanta ValueError se a malha estiver vazia, sem CRS ou gerar geometria inválida.
    """
    if len(gdf_malha_municipio) == 0:
        raise ValueError("GeoDataFrame da malha municipal está vazio.")
    if gdf_malha_municipio.crs is None:
        raise ValueError("GeoDataFrame da malha municipal deve possuir CRS definido.")

    gdf_metrico = (
        gdf_malha_municipio
        if str(gdf_malha_municipio.crs) == config.CRS_METRICO
        else gdf_malha_municipio.to_crs(config.CRS_METRICO)
    )
    geom_unida = gdf_metrico.union_all()
    if geom_unida is None or geom_unida.is_empty:
        raise ValueError("União dos setores municipais resultou em geometria vazia.")

    geom_simp = geom_unida.simplify(
        config.TOLERANCIA_SIMPLIFICACAO_LIMITE_M,
        preserve_topology=True,
    )
    saida = gpd.GeoDataFrame(geometry=[geom_simp], crs=config.CRS_METRICO)
    _validar_geometrias_poligonais(saida, "limite_municipal (métrico)")
    saida_web = saida.to_crs(config.CRS_WEB)
    _validar_geometrias_poligonais(saida_web, "limite_municipal (WGS84)")
    return saida_web.reset_index(drop=True)


def montar_bairros(
    df_bairros: pd.DataFrame,
    populacao_base: int | None = None,
) -> list[dict[str, Any]]:
    """Converte a tabela de bairros em lista ordenada por pessoas acima de 800 m.

    Retorna lista de dicionários com contagens inteiras e percentuais copiados em %.
    Levanta KeyError para colunas ausentes e ValueError para nulos ou soma divergente.
    """
    colunas_req = (
        "NM_BAIRRO",
        "n_setores",
        "pop_base",
        "pop_acima_400",
        "pct_acima_400",
        "pop_acima_800",
        "pct_acima_800",
    )
    _validar_colunas(df_bairros, colunas_req, "df_bairros")
    if len(df_bairros) == 0:
        raise ValueError("Tabela de bairros está vazia.")
    if df_bairros["NM_BAIRRO"].isna().any():
        raise ValueError("Coluna 'NM_BAIRRO' contém valores nulos.")

    nomes = df_bairros["NM_BAIRRO"].astype(str).str.strip()
    if nomes.duplicated().any():
        raise ValueError("Coluna 'NM_BAIRRO' contém bairros duplicados.")

    registros: list[dict[str, Any]] = []
    for idx, row in df_bairros.iterrows():
        registros.append(
            {
                "bairro": str(nomes.loc[idx]),
                "setores": int(row["n_setores"]),
                "pessoas_base": int(row["pop_base"]),
                "pessoas_acima_400": int(row["pop_acima_400"]),
                "pessoas_acima_800": int(row["pop_acima_800"]),
                "pct_acima_400": float(row["pct_acima_400"]),
                "pct_acima_800": float(row["pct_acima_800"]),
            }
        )

    if populacao_base is not None:
        soma_bairros = sum(item["pessoas_base"] for item in registros)
        if soma_bairros != int(populacao_base):
            raise ValueError(
                f"Soma de pessoas_base nos bairros ({soma_bairros}) difere da população "
                f"da base de setores ({int(populacao_base)})."
            )

    registros.sort(key=lambda item: (-item["pessoas_acima_800"], item["bairro"]))
    return registros


def _numero_json_limpo(valor: float) -> int | float:
    return int(round(valor)) if float(valor).is_integer() else float(valor)


def _montar_secao_renda(gdf_setores: gpd.GeoDataFrame) -> dict[str, Any]:
    df_cob = renda.tabela_cobertura_renda(gdf_setores)
    cobertura: dict[str, dict[str, int]] = {}
    for _, row in df_cob.iterrows():
        chave = MAPA_COBERTURA_RENDA[str(row["parte"])]
        cobertura[chave] = {
            "setores": int(row["n_setores"]),
            "pessoas": int(row["pop_total"]),
        }

    mediana = float(renda.calcular_mediana_ponderada_renda(gdf_setores))

    df_q = renda.tabela_quintis_renda(gdf_setores).sort_values("quintil_renda")
    quintis = [
        {
            "quintil": int(row["quintil_renda"]),
            "setores": int(row["n_setores"]),
            "pessoas": int(row["pop_base"]),
            "renda_min": float(row["renda_min"]),
            "renda_max": float(row["renda_max"]),
            "pessoas_acima_400": int(row["pop_acima_400"]),
            "pessoas_acima_800": int(row["pop_acima_800"]),
        }
        for _, row in df_q.iterrows()
    ]

    df_fcu_q = renda.tabela_fcu_quintis_renda(gdf_setores)
    fcu_por_quintil: list[dict[str, int]] = []
    for quintil in range(1, config.N_QUINTIS_RENDA + 1):
        sub = df_fcu_q.loc[df_fcu_q["quintil_renda"] == quintil].set_index("recorte")
        fcu_por_quintil.append(
            {
                "quintil": quintil,
                "pessoas_base_fcu": int(sub.loc[indicadores.ROTULO_FCU, "pop_base"]),
                "pessoas_acima_800_fcu": int(sub.loc[indicadores.ROTULO_FCU, "pop_acima_800"]),
                "pessoas_base_demais": int(sub.loc[indicadores.ROTULO_DEMAIS, "pop_base"]),
                "pessoas_acima_800_demais": int(
                    sub.loc[indicadores.ROTULO_DEMAIS, "pop_acima_800"]
                ),
            }
        )

    df_2x2 = renda.tabela_renda_distancia_2x2(gdf_setores)
    matriz_2x2 = {
        MAPA_CLASSE_RENDA[str(row["classe_renda_distancia"])]: {
            "pessoas": int(row["pop_base"]),
            "setores": int(row["n_setores"]),
        }
        for _, row in df_2x2.iterrows()
    }

    return {
        "cobertura": cobertura,
        "mediana_ponderada": mediana,
        "quintis": quintis,
        "fcu_por_quintil": fcu_por_quintil,
        "matriz_2x2": matriz_2x2,
    }


def _montar_secao_equipamentos(
    gdf_setores: gpd.GeoDataFrame,
    gdf_espacos: gpd.GeoDataFrame,
    df_funil_equipamentos: pd.DataFrame | None,
    fonte_equipamentos_osm: Path | str | Mapping[str, Any],
) -> dict[str, Any]:
    corte_b = int(config.CENARIOS_ESTRUTURA_CORTES["B"])
    corte_c = int(config.CENARIOS_ESTRUTURA_CORTES["C"])
    col_tipos = config.COL_SCORE_ESTRUTURA

    if df_funil_equipamentos is None:
        df_el, gdf_eq = equipamentos.extrair_equipamentos_osm(fonte_equipamentos_osm)
        _, _, df_funil = equipamentos.associar_equipamentos_espacos(
            gdf_espacos, gdf_eq, df_elementos=df_el
        )
    else:
        df_funil = df_funil_equipamentos

    funil_idx = df_funil.set_index("categoria")
    funil = {
        tipo: {
            "baixados": int(funil_idx.loc[tipo, "n_baixados"]),
            "associados": int(funil_idx.loc[tipo, "n_associados"]),
            "pares": int(funil_idx.loc[tipo, "n_pares_equipamento_espaco"]),
        }
        for tipo in config.CATEGORIAS_EQUIPAMENTOS
    }

    df_leituras = cenarios_estrutura.tabela_indicadores_cenarios(gdf_setores)
    leituras = {
        MAPA_LEITURAS_EQUIPAMENTOS[str(row["cenario"])]: {
            "pessoas_acima_400": int(row["pop_acima_400"]),
            "pessoas_acima_800": int(row["pop_acima_800"]),
        }
        for _, row in df_leituras.iterrows()
    }

    return {
        "espacos_com_ao_menos_1_tipo": int((gdf_espacos[col_tipos] >= corte_b).sum()),
        "espacos_com_2_ou_mais_tipos": int((gdf_espacos[col_tipos] >= corte_c).sum()),
        "funil": funil,
        "leituras": leituras,
    }


def montar_resumo_indicadores(
    gdf_setores: gpd.GeoDataFrame,
    gdf_espacos: gpd.GeoDataFrame,
    df_funil_equipamentos: pd.DataFrame | None = None,
    fonte_equipamentos_osm: Path | str | Mapping[str, Any] = (
        config.RAW_DIR / config.OSM_EQUIPAMENTOS_RAW_FILENAME
    ),
) -> dict[str, Any]:
    """Calcula o resumo estruturado de indicadores em contagens brutas, metros e BRL.

    Retorna dicionário aninhado sem percentuais nem textos formatados.
    Levanta KeyError para colunas ausentes e ValueError para dados ou contagens inválidas.
    """
    _validar_colunas(
        gdf_setores,
        ("pop_total", "sem_moradores", "faixa_distancia", "dist_min_m"),
        "gdf_setores",
    )
    _validar_colunas(gdf_espacos, ("id_espaco", config.COL_SCORE_ESTRUTURA), "gdf_espacos")

    mask_sem = gdf_setores["sem_moradores"].astype(bool)
    com_moradores = gdf_setores.loc[~mask_sem]

    base = {
        "pessoas": int(com_moradores["pop_total"].sum()),
        "setores_com_moradores": int(len(com_moradores)),
        "setores_urbanos": int(len(gdf_setores)),
        "setores_sem_moradores": int(mask_sem.sum()),
        "espacos": int(len(gdf_espacos)),
        "data_referencia_osm": config.OSM_SNAPSHOT,
    }

    df_faixas = proximidade.resumo_faixas(com_moradores, "pop_total", "faixa_distancia")
    faixas_idx = df_faixas.set_index("faixa")
    faixas = {
        fx: {
            "pessoas": int(faixas_idx.loc[fx, "populacao"]),
            "setores": int(faixas_idx.loc[fx, "n_setores"]),
        }
        for fx in FAIXAS_VALIDAS
    }

    acima = {
        str(int(limiar)): {
            "pessoas": int(
                proximidade.populacao_acima(com_moradores, limiar, "pop_total", "dist_min_m")[0]
            )
        }
        for limiar in config.LIMIARES_DISTANCIA_M
    }

    df_rec = indicadores.tabela_indicadores_recortes(gdf_setores)
    recortes = {
        MAPA_RECORTES[str(row["recorte"])]: {
            "setores": int(row["n_setores"]),
            "pessoas_base": int(row["pop_base"]),
            "pessoas_acima_400": int(row["pop_acima_400"]),
            "pessoas_acima_800": int(row["pop_acima_800"]),
        }
        for _, row in df_rec.iterrows()
    }

    convencoes = {
        "limiares_m": [_numero_json_limpo(lim) for lim in config.LIMIARES_DISTANCIA_M],
        "area_minima_m2": _numero_json_limpo(config.AREA_MINIMA_M2),
        "faixas_area": [
            {
                "min_m2": _numero_json_limpo(lo),
                "max_m2": None if math.isinf(hi) else _numero_json_limpo(hi),
                "rotulo": rotulo_faixa_area(lo, hi),
            }
            for lo, hi in config.PORTES_ESPACOS_M2.values()
        ],
        "faixa_equipamentos_m": _numero_json_limpo(config.BUFFER_EQUIPAMENTOS_M),
    }

    return {
        "base": base,
        "faixas": faixas,
        "acima": acima,
        "recortes": recortes,
        "renda": _montar_secao_renda(gdf_setores),
        "equipamentos": _montar_secao_equipamentos(
            gdf_setores, gdf_espacos, df_funil_equipamentos, fonte_equipamentos_osm
        ),
        "convencoes": convencoes,
    }


def _assert_igual_int(chave: str, nome_csv: str, val_resumo: Any, val_csv: Any) -> None:
    if int(val_resumo) != int(val_csv):
        raise ValueError(
            f"Divergência em '{chave}' ({nome_csv}): resumo={val_resumo}, csv={val_csv}."
        )


def _assert_igual_float(
    chave: str, nome_csv: str, val_resumo: Any, val_csv: Any, abs_tol: float = 1e-6
) -> None:
    if not math.isclose(float(val_resumo), float(val_csv), rel_tol=1e-9, abs_tol=abs_tol):
        raise ValueError(
            f"Divergência em '{chave}' ({nome_csv}): resumo={val_resumo}, csv={val_csv}."
        )


def verificar_resumo_contra_csv(
    resumo: Mapping[str, Any],
    caminho_processed: Path | str = config.PROCESSED_DIR,
) -> None:
    """Confere todos os valores do resumo que possuem par nos CSVs processados.

    Não retorna valor em caso de sucesso.
    Levanta FileNotFoundError se faltar CSV e ValueError em português se houver divergência.
    """
    pasta = config.resolver_caminho(caminho_processed)

    df_rec = pd.read_csv(pasta / "indicadores_recortes.csv").set_index("recorte")
    tot = df_rec.loc[indicadores.ROTULO_TOTAL]
    _assert_igual_int(
        "base.pessoas",
        "indicadores_recortes.csv",
        resumo["base"]["pessoas"],
        tot["pop_base"],
    )
    _assert_igual_int(
        "base.setores_com_moradores",
        "indicadores_recortes.csv",
        resumo["base"]["setores_com_moradores"],
        tot["n_setores"],
    )
    _assert_igual_int(
        "acima.400.pessoas",
        "indicadores_recortes.csv",
        resumo["acima"]["400"]["pessoas"],
        tot["pop_acima_400"],
    )
    _assert_igual_int(
        "acima.800.pessoas",
        "indicadores_recortes.csv",
        resumo["acima"]["800"]["pessoas"],
        tot["pop_acima_800"],
    )
    _assert_igual_int(
        "faixas.ate_400.pessoas",
        "indicadores_recortes.csv",
        resumo["faixas"]["ate_400"]["pessoas"],
        int(tot["pop_base"]) - int(tot["pop_acima_400"]),
    )
    _assert_igual_int(
        "faixas.400_800.pessoas",
        "indicadores_recortes.csv",
        resumo["faixas"]["400_800"]["pessoas"],
        int(tot["pop_acima_400"]) - int(tot["pop_acima_800"]),
    )
    _assert_igual_int(
        "faixas.acima_800.pessoas",
        "indicadores_recortes.csv",
        resumo["faixas"]["acima_800"]["pessoas"],
        tot["pop_acima_800"],
    )
    for rotulo, chave_rec in MAPA_RECORTES.items():
        linha = df_rec.loc[rotulo]
        rec = resumo["recortes"][chave_rec]
        _assert_igual_int(
            f"recortes.{chave_rec}.setores",
            "indicadores_recortes.csv",
            rec["setores"],
            linha["n_setores"],
        )
        _assert_igual_int(
            f"recortes.{chave_rec}.pessoas_base",
            "indicadores_recortes.csv",
            rec["pessoas_base"],
            linha["pop_base"],
        )
        _assert_igual_int(
            f"recortes.{chave_rec}.pessoas_acima_400",
            "indicadores_recortes.csv",
            rec["pessoas_acima_400"],
            linha["pop_acima_400"],
        )
        _assert_igual_int(
            f"recortes.{chave_rec}.pessoas_acima_800",
            "indicadores_recortes.csv",
            rec["pessoas_acima_800"],
            linha["pop_acima_800"],
        )

    df_cob = pd.read_csv(pasta / "indicadores_renda_cobertura.csv").set_index("parte")
    _assert_igual_int(
        "base.setores_urbanos",
        "indicadores_renda_cobertura.csv",
        resumo["base"]["setores_urbanos"],
        df_cob["n_setores"].sum(),
    )
    _assert_igual_int(
        "base.setores_sem_moradores",
        "indicadores_renda_cobertura.csv",
        resumo["base"]["setores_sem_moradores"],
        df_cob.loc[renda.ROTULO_SEM_MORADORES, "n_setores"],
    )
    for rotulo, chave_cob in MAPA_COBERTURA_RENDA.items():
        cob = resumo["renda"]["cobertura"][chave_cob]
        _assert_igual_int(
            f"renda.cobertura.{chave_cob}.setores",
            "indicadores_renda_cobertura.csv",
            cob["setores"],
            df_cob.loc[rotulo, "n_setores"],
        )
        _assert_igual_int(
            f"renda.cobertura.{chave_cob}.pessoas",
            "indicadores_renda_cobertura.csv",
            cob["pessoas"],
            df_cob.loc[rotulo, "pop_total"],
        )

    df_q = pd.read_csv(pasta / "indicadores_renda.csv").set_index("quintil_renda")
    for item in resumo["renda"]["quintis"]:
        q = int(item["quintil"])
        linha = df_q.loc[q]
        _assert_igual_int(
            f"renda.quintis[{q}].setores",
            "indicadores_renda.csv",
            item["setores"],
            linha["n_setores"],
        )
        _assert_igual_int(
            f"renda.quintis[{q}].pessoas",
            "indicadores_renda.csv",
            item["pessoas"],
            linha["pop_base"],
        )
        _assert_igual_float(
            f"renda.quintis[{q}].renda_min",
            "indicadores_renda.csv",
            item["renda_min"],
            linha["renda_min"],
        )
        _assert_igual_float(
            f"renda.quintis[{q}].renda_max",
            "indicadores_renda.csv",
            item["renda_max"],
            linha["renda_max"],
        )
        _assert_igual_int(
            f"renda.quintis[{q}].pessoas_acima_400",
            "indicadores_renda.csv",
            item["pessoas_acima_400"],
            linha["pop_acima_400"],
        )
        _assert_igual_int(
            f"renda.quintis[{q}].pessoas_acima_800",
            "indicadores_renda.csv",
            item["pessoas_acima_800"],
            linha["pop_acima_800"],
        )

    df_fq = pd.read_csv(pasta / "indicadores_renda_fcu.csv").set_index(["quintil_renda", "recorte"])
    for item in resumo["renda"]["fcu_por_quintil"]:
        q = int(item["quintil"])
        _assert_igual_int(
            f"renda.fcu_por_quintil[{q}].pessoas_base_fcu",
            "indicadores_renda_fcu.csv",
            item["pessoas_base_fcu"],
            df_fq.loc[(q, indicadores.ROTULO_FCU), "pop_base"],
        )
        _assert_igual_int(
            f"renda.fcu_por_quintil[{q}].pessoas_acima_800_fcu",
            "indicadores_renda_fcu.csv",
            item["pessoas_acima_800_fcu"],
            df_fq.loc[(q, indicadores.ROTULO_FCU), "pop_acima_800"],
        )
        _assert_igual_int(
            f"renda.fcu_por_quintil[{q}].pessoas_base_demais",
            "indicadores_renda_fcu.csv",
            item["pessoas_base_demais"],
            df_fq.loc[(q, indicadores.ROTULO_DEMAIS), "pop_base"],
        )
        _assert_igual_int(
            f"renda.fcu_por_quintil[{q}].pessoas_acima_800_demais",
            "indicadores_renda_fcu.csv",
            item["pessoas_acima_800_demais"],
            df_fq.loc[(q, indicadores.ROTULO_DEMAIS), "pop_acima_800"],
        )

    df_2x2 = pd.read_csv(pasta / "indicadores_renda_2x2.csv").set_index("classe_renda_distancia")
    for rotulo, chave_cls in MAPA_CLASSE_RENDA.items():
        cel = resumo["renda"]["matriz_2x2"][chave_cls]
        _assert_igual_int(
            f"renda.matriz_2x2.{chave_cls}.setores",
            "indicadores_renda_2x2.csv",
            cel["setores"],
            df_2x2.loc[rotulo, "n_setores"],
        )
        _assert_igual_int(
            f"renda.matriz_2x2.{chave_cls}.pessoas",
            "indicadores_renda_2x2.csv",
            cel["pessoas"],
            df_2x2.loc[rotulo, "pop_base"],
        )

    df_cen = pd.read_csv(pasta / "estrutura_cenarios.csv").set_index("cenario")
    for cod, chave_leitura in MAPA_LEITURAS_EQUIPAMENTOS.items():
        leit = resumo["equipamentos"]["leituras"][chave_leitura]
        _assert_igual_int(
            f"equipamentos.leituras.{chave_leitura}.pessoas_acima_400",
            "estrutura_cenarios.csv",
            leit["pessoas_acima_400"],
            df_cen.loc[cod, "pop_acima_400"],
        )
        _assert_igual_int(
            f"equipamentos.leituras.{chave_leitura}.pessoas_acima_800",
            "estrutura_cenarios.csv",
            leit["pessoas_acima_800"],
            df_cen.loc[cod, "pop_acima_800"],
        )

    df_fun = pd.read_csv(pasta / "equipamentos_funil.csv").set_index("categoria")
    for tipo in config.CATEGORIAS_EQUIPAMENTOS:
        item_f = resumo["equipamentos"]["funil"][tipo]
        _assert_igual_int(
            f"equipamentos.funil.{tipo}.baixados",
            "equipamentos_funil.csv",
            item_f["baixados"],
            df_fun.loc[tipo, "n_baixados"],
        )
        _assert_igual_int(
            f"equipamentos.funil.{tipo}.associados",
            "equipamentos_funil.csv",
            item_f["associados"],
            df_fun.loc[tipo, "n_associados"],
        )
        _assert_igual_int(
            f"equipamentos.funil.{tipo}.pares",
            "equipamentos_funil.csv",
            item_f["pares"],
            df_fun.loc[tipo, "n_pares_equipamento_espaco"],
        )

    df_sp = pd.read_csv(pasta / "estrutura_score_porte.csv")
    df_sp_tot = df_sp.loc[df_sp["porte"] == "Total"]
    _assert_igual_int(
        "base.espacos",
        "estrutura_score_porte.csv",
        resumo["base"]["espacos"],
        df_sp_tot["n_espacos"].sum(),
    )
    _assert_igual_int(
        "equipamentos.espacos_com_ao_menos_1_tipo",
        "estrutura_score_porte.csv",
        resumo["equipamentos"]["espacos_com_ao_menos_1_tipo"],
        df_sp_tot.loc[df_sp_tot["score_estrutura"] >= 1, "n_espacos"].sum(),
    )
    _assert_igual_int(
        "equipamentos.espacos_com_2_ou_mais_tipos",
        "estrutura_score_porte.csv",
        resumo["equipamentos"]["espacos_com_2_ou_mais_tipos"],
        df_sp_tot.loc[df_sp_tot["score_estrutura"] >= 2, "n_espacos"].sum(),
    )


def _validar_string_sem_caminho_absoluto(texto: str) -> None:
    raiz = str(config.ROOT_DIR.resolve())
    home = str(Path.home().resolve())
    if (
        raiz in texto
        or home in texto
        or texto.startswith("/")
        or texto.startswith("~/")
        or bool(_PADRAO_DRIVE_WINDOWS.match(texto))
    ):
        raise ValueError(f"Conteúdo proibido com caminho absoluto detectado: '{texto}'.")


def _normalizar_valor_json(valor: Any) -> Any:
    if valor is None or isinstance(valor, (bool, np.bool_)):
        return None if valor is None else bool(valor)
    if isinstance(valor, (int, np.integer)):
        return int(valor)
    if isinstance(valor, (float, np.floating)):
        v = float(valor)
        if math.isnan(v) or math.isinf(v):
            return None if math.isnan(v) else _raise_infinito(v)
        return v
    if isinstance(valor, Path):
        raise ValueError(f"Objeto Path não pode ser serializado no conteúdo JSON: {valor}.")
    if isinstance(valor, str):
        _validar_string_sem_caminho_absoluto(valor)
        return valor
    if isinstance(valor, Mapping):
        return {str(k): _normalizar_valor_json(v) for k, v in valor.items()}
    if isinstance(valor, (list, tuple)):
        return [_normalizar_valor_json(v) for v in valor]
    if pd.isna(valor):
        return None
    raise TypeError(f"Tipo não serializável em JSON: {type(valor).__name__}.")


def _raise_infinito(valor: float) -> float:
    raise ValueError(f"Valor float não finito não permitido em JSON: {valor}.")


def _arredondar_coords(coords: Any, casas: int) -> Any:
    if isinstance(coords, (list, tuple)):
        if coords and isinstance(coords[0], (int, float, np.number)):
            return [round(float(coords[0]), casas) + 0.0, round(float(coords[1]), casas) + 0.0]
        return [_arredondar_coords(item, casas) for item in coords]
    return coords


def _serializar_json_texto(objeto: Any) -> str:
    limpo = _normalizar_valor_json(objeto)
    return json.dumps(limpo, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _serializar_geojson_texto(gdf: gpd.GeoDataFrame) -> str:
    if gdf.crs is None or not str(gdf.crs).endswith("4326"):
        raise ValueError("GeoDataFrame para GeoJSON deve estar em EPSG:4326.")
    if gdf.geometry.isna().any() or gdf.geometry.is_empty.any():
        raise ValueError("GeoDataFrame para GeoJSON contém geometria nula ou vazia.")

    casas = int(config.CASAS_DECIMAIS_COORDENADAS)
    cols_prop = [c for c in gdf.columns if c != gdf.geometry.name]
    feicoes: list[dict[str, Any]] = []
    for idx in range(len(gdf)):
        props = {col: _normalizar_valor_json(gdf[col].iloc[idx]) for col in cols_prop}
        geom_dict = mapping(gdf.geometry.iloc[idx])
        geom_limpa: dict[str, Any] = {"type": geom_dict["type"]}
        if "coordinates" in geom_dict:
            geom_limpa["coordinates"] = _arredondar_coords(geom_dict["coordinates"], casas)
        elif "geometries" in geom_dict:
            geom_limpa["geometries"] = [
                {
                    "type": sub["type"],
                    "coordinates": _arredondar_coords(sub["coordinates"], casas),
                }
                for sub in geom_dict["geometries"]
            ]
        feicoes.append({"type": "Feature", "geometry": geom_limpa, "properties": props})

    colecao = {"type": "FeatureCollection", "features": feicoes}
    return json.dumps(colecao, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _validar_destino_docs_data(caminho: Path | str) -> Path:
    destino = config.resolver_caminho(caminho).resolve()
    base = config.DOCS_DATA_DIR.resolve()
    if destino == base or not destino.is_relative_to(base):
        raise ValueError(f"Caminho fora de DOCS_DATA_DIR recusado: {caminho}.")
    destino.parent.mkdir(parents=True, exist_ok=True)
    return destino


def gravar_geojson(gdf: gpd.GeoDataFrame, caminho: Path | str) -> int:
    """Grava GeoDataFrame em GeoJSON compacto UTF-8 dentro de DOCS_DATA_DIR.

    Retorna o tamanho do arquivo gravado em bytes.
    Levanta ValueError se o caminho estiver fora de DOCS_DATA_DIR ou houver dados inválidos.
    """
    destino = _validar_destino_docs_data(caminho)
    conteudo = _serializar_geojson_texto(gdf).encode("utf-8")
    destino.write_bytes(conteudo)
    return len(conteudo)


def gravar_json(objeto: Any, caminho: Path | str) -> int:
    """Grava objeto em JSON compacto UTF-8 dentro de DOCS_DATA_DIR.

    Retorna o tamanho do arquivo gravado em bytes.
    Levanta ValueError se o caminho estiver fora de DOCS_DATA_DIR ou houver caminho absoluto.
    """
    destino = _validar_destino_docs_data(caminho)
    conteudo = _serializar_json_texto(objeto).encode("utf-8")
    destino.write_bytes(conteudo)
    return len(conteudo)


def verificar_limite(gdf_limite: gpd.GeoDataFrame) -> None:
    """Valida silenciosamente o limite municipal em WGS 84 via asserções.

    Não retorna valor. Levanta AssertionError se qualquer invariante falhar.
    """
    assert len(gdf_limite) == 1, "Limite municipal deve conter exatamente 1 feição."
    assert gdf_limite.crs is not None and str(gdf_limite.crs).endswith("4326"), (
        "Limite municipal deve estar em EPSG:4326."
    )
    geom = gdf_limite.geometry.iloc[0]
    assert geom is not None and not geom.is_empty, "Limite municipal vazio."
    assert geom.is_valid, "Limite municipal inválido."
    assert geom.geom_type in {"Polygon", "MultiPolygon"}, "Limite municipal deve ser poligonal."
    minx, miny, maxx, maxy = gdf_limite.total_bounds
    assert all(math.isfinite(float(v)) for v in (minx, miny, maxx, maxy)), "Limites não finitos."
    assert -180.0 <= minx < maxx <= 180.0 and -90.0 <= miny < maxy <= 90.0, (
        "Limites geográficos fora da faixa WGS 84."
    )


def verificar_pontos_setores(
    pontos: gpd.GeoDataFrame,
    gdf_setores: gpd.GeoDataFrame,
    gdf_limite: gpd.GeoDataFrame,
) -> None:
    """Valida silenciosamente a camada pontual dos setores contra a origem e o limite.

    Não retorna valor. Levanta AssertionError se qualquer invariante falhar.
    """
    verificar_limite(gdf_limite)
    assert pontos.crs is not None and str(pontos.crs).endswith("4326"), (
        "Pontos devem estar em EPSG:4326."
    )
    assert tuple(c for c in pontos.columns if c != pontos.geometry.name) == COLUNAS_PONTOS_SETORES
    assert not pontos.geometry.isna().any() and not pontos.geometry.is_empty.any()
    assert set(pontos.geometry.geom_type) == {"Point"}

    com = gdf_setores.loc[~gdf_setores["sem_moradores"].astype(bool)]
    assert len(pontos) == len(com)
    assert int(pontos["pessoas"].sum()) == int(com["pop_total"].sum())
    assert not pontos["cd_setor"].isna().any() and pontos["cd_setor"].is_unique
    assert set(pontos["cd_setor"]) == set(com["CD_SETOR"].astype(str).str.strip())

    for col_faixa in ("faixa", "faixa_b", "faixa_c"):
        assert set(pontos[col_faixa]).issubset(set(FAIXAS_VALIDAS))

    for val_q in pontos["quintil"].tolist():
        assert val_q is None or (isinstance(val_q, int) and 1 <= val_q <= config.N_QUINTIS_RENDA)
    for val_c in pontos["classe_renda"].tolist():
        assert val_c is None or val_c in set(MAPA_CLASSE_RENDA.values())

    assert int(pontos["fcu"].sum()) == int(com["is_fcu"].astype(bool).sum())
    n_sig_0_14 = int(com["sigilo_0_14"].astype(bool).sum())
    assert sum(v is None for v in pontos["pessoas_0_14"].tolist()) == n_sig_0_14
    soma_0_14 = sum(int(v) for v in pontos["pessoas_0_14"].tolist() if v is not None)
    pop_0_14_valida = com.loc[~com["sigilo_0_14"].astype(bool), "pop_0_14"].sum()
    assert soma_0_14 == int(round(float(pop_0_14_valida)))

    n_sig_60 = int(com["sigilo_60_mais"].astype(bool).sum())
    assert sum(v is None for v in pontos["pessoas_60_mais"].tolist()) == n_sig_60
    soma_60 = sum(int(v) for v in pontos["pessoas_60_mais"].tolist() if v is not None)
    assert soma_60 == int(
        round(float(com.loc[~com["sigilo_60_mais"].astype(bool), "pop_60_mais"].sum()))
    )

    pares_ordem = list(zip(pontos["pessoas"].tolist(), pontos["cd_setor"].tolist(), strict=True))
    assert pares_ordem == sorted(pares_ordem, key=lambda x: (-x[0], x[1]))

    minx, miny, maxx, maxy = gdf_limite.total_bounds
    xs = pontos.geometry.x
    ys = pontos.geometry.y
    assert ((xs >= minx) & (xs <= maxx) & (ys >= miny) & (ys <= maxy)).all()


def verificar_espacos(
    espacos: gpd.GeoDataFrame,
    gdf_espacos_origem: gpd.GeoDataFrame,
    gdf_limite: gpd.GeoDataFrame,
) -> None:
    """Valida silenciosamente os polígonos dos espaços contra a origem e o limite.

    Não retorna valor. Levanta AssertionError se qualquer invariante falhar.
    """
    verificar_limite(gdf_limite)
    assert espacos.crs is not None and str(espacos.crs).endswith("4326"), (
        "Espaços devem estar em EPSG:4326."
    )
    assert tuple(c for c in espacos.columns if c != espacos.geometry.name) == COLUNAS_ESPACOS
    assert not espacos.geometry.isna().any() and not espacos.geometry.is_empty.any()
    assert espacos.geometry.is_valid.all()
    assert set(espacos.geometry.geom_type).issubset({"Polygon", "MultiPolygon"})

    assert len(espacos) == len(gdf_espacos_origem)
    assert not espacos["id"].isna().any() and espacos["id"].is_unique
    assert set(espacos["id"].astype(int)) == set(gdf_espacos_origem["id_espaco"].astype(int))

    rotulos_validos = {rotulo_faixa_area(lo, hi) for lo, hi in config.PORTES_ESPACOS_M2.values()}
    assert set(espacos["faixa_area"]).issubset(rotulos_validos)
    assert int(espacos["area_m2"].sum()) == int(
        np.round(gdf_espacos_origem["area_m2"].to_numpy(dtype=float)).sum()
    )

    for col_out, col_in in (
        ("infantil", "tem_infantil"),
        ("esporte", "tem_esporte"),
        ("permanencia", "tem_permanencia"),
        ("iluminacao", "tem_iluminacao"),
    ):
        assert int(espacos[col_out].sum()) == int(gdf_espacos_origem[col_in].astype(bool).sum())

    soma_flags = (
        espacos["infantil"].astype(int)
        + espacos["esporte"].astype(int)
        + espacos["permanencia"].astype(int)
        + espacos["iluminacao"].astype(int)
    )
    assert (espacos["tipos"].astype(int) == soma_flags).all()
    assert int(espacos["tipos"].sum()) == int(gdf_espacos_origem[config.COL_SCORE_ESTRUTURA].sum())

    # Espaços foram coletados na caixa municipal expandida por BUFFER_BBOX_M
    lim_metrico = gdf_limite.to_crs(config.CRS_METRICO)
    caixa_m = box(*lim_metrico.total_bounds).buffer(config.BUFFER_BBOX_M)
    caixa_web = gpd.GeoSeries([caixa_m], crs=config.CRS_METRICO).to_crs(config.CRS_WEB).iloc[0]
    assert espacos.geometry.intersects(caixa_web).all()
