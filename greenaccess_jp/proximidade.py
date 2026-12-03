"""Cálculo de distância euclidiana até a borda, classificação em faixas e indicadores ponderados."""

from __future__ import annotations

from typing import Any, NamedTuple, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd

from greenaccess_jp import config

CATEGORIAS_FAIXAS_DISTANCIA: tuple[str, ...] = ("ate_400", "400_800", "acima_800")

MAPA_ROTULOS_FAIXAS: dict[str, str] = {
    "ate_400": config.FAIXAS_DISTANCIA_ROTULOS[0],
    "400_800": config.FAIXAS_DISTANCIA_ROTULOS[1],
    "acima_800": config.FAIXAS_DISTANCIA_ROTULOS[2],
}


class ResultadoPopulacaoAcima(NamedTuple):
    """Resultado consolidado da população acima de determinado limiar de distância."""

    numerador: int | float
    denominador: int | float
    n_setores_numerador: int
    n_setores_denominador: int
    pct: float


class ResultadoComparacaoFaixas(NamedTuple):
    """Resultado consolidado da comparação entre duas classificações de faixas."""

    n_setores_mudaram: int
    populacao_mudou: int
    tabela_transicao: pd.DataFrame


class ZonaCobertura(dict):
    """Resultado de cobertura para uma zona de distância recortada na área de referência."""

    def __init__(self, geometria: Any, area_m2: float) -> None:
        super().__init__(geometria=geometria, area_m2=float(area_m2))

    @property
    def geometria(self) -> Any:
        """Geometria da zona de distância."""
        return self["geometria"]

    @property
    def area_m2(self) -> float:
        """Área da zona de distância em metros quadrados."""
        return self["area_m2"]


def formatar_numero_br(valor: int | float, casas_decimais: int | None = None) -> str:
    """Formata número no padrão brasileiro: ponto para milhar e vírgula para decimal.

    Se o valor for float não inteiro e casas_decimais for None, levanta ValueError.
    """
    if casas_decimais is None:
        if isinstance(valor, (int, np.integer)):
            return f"{valor:,}".replace(",", ".")
        val_float = float(valor)
        if val_float.is_integer():
            return f"{int(val_float):,}".replace(",", ".")
        raise ValueError(
            f"Valor float não inteiro ({valor}) requer especificação explícita de casas_decimais."
        )

    if casas_decimais == 0:
        return f"{int(round(valor)):,}".replace(",", ".")

    partes = f"{valor:,.{casas_decimais}f}".split(".")
    inteiro = partes[0].replace(",", ".")
    decimal = partes[1]
    return f"{inteiro},{decimal}"


def pontos_representativos(setores: gpd.GeoDataFrame | gpd.GeoSeries) -> gpd.GeoSeries:
    """Calcula os pontos representativos dos setores censitários.

    Garante que o ponto gerado esteja contido no polígono do setor (borda incluída),
    preservando o índice e o sistema de referência de coordenadas (CRS).
    """
    geom = setores.geometry if isinstance(setores, gpd.GeoDataFrame) else setores
    return geom.representative_point()


def centroides_com_fallback(
    setores: gpd.GeoDataFrame | gpd.GeoSeries,
) -> tuple[gpd.GeoSeries, pd.Series]:
    """Calcula centroides dos setores com fallback para representative_point.

    Retorna tupla com pontos (mesmo índice e CRS) e série booleana 'usou_centroide'.
    Adota representative_point como fallback quando o centroide não fica contido no polígono.
    """
    geom = setores.geometry if isinstance(setores, gpd.GeoDataFrame) else setores
    crs = geom.crs
    centroides = geom.centroid
    rep_points = geom.representative_point()

    usou_centroide = geom.covers(centroides)

    pontos_finais = centroides.where(usou_centroide, other=rep_points)
    geo_pontos = gpd.GeoSeries(pontos_finais, index=geom.index, crs=crs)
    serie_usou = pd.Series(usou_centroide, index=geom.index, name="usou_centroide")

    return geo_pontos, serie_usou


def distancia_ao_espaco_mais_proximo(
    pontos: gpd.GeoDataFrame,
    espacos: gpd.GeoDataFrame,
    col_id_ponto: str,
    col_id_espaco: str,
    col_area_espaco: str,
) -> pd.DataFrame:
    """Calcula a distância euclidiana do ponto representativo à borda do espaço mais próximo.

    Pontos no interior do espaço têm distância 0.0 metros. Empates na distância mínima
    são resolvidos pela maior área e menor identificador. Retorna DataFrame com
    col_id_ponto, id_espaco_prox, dist_min_m e n_candidatos_empate.
    Exige CRS métrico projetado idêntico em ambas as camadas.
    """
    if pontos.crs is None or espacos.crs is None:
        raise ValueError("Ambas as entradas devem possuir CRS definido e projetado.")
    if pontos.crs != espacos.crs:
        raise ValueError(f"CRS incompatível entre pontos ({pontos.crs}) e espaços ({espacos.crs}).")
    if not pontos.crs.is_projected:
        raise ValueError("O CRS deve ser projetado métrico (ex.: SIRGAS 2000 / UTM 25S).")

    if len(espacos) == 0:
        raise ValueError("O conjunto de espaços não pode ser vazio.")

    if pontos[col_id_ponto].duplicated().any():
        raise ValueError(f"Identificadores duplicados na coluna de pontos: {col_id_ponto}.")

    pts = pontos[[col_id_ponto, pontos.geometry.name]].copy()
    esp = espacos[[col_id_espaco, col_area_espaco, espacos.geometry.name]].copy()

    # sjoin_nearest retorna todas as ocorrências em caso de empate na distância mínima.
    juncao = gpd.sjoin_nearest(
        pts,
        esp,
        how="left",
        distance_col="dist_min_m",
    )

    if juncao["dist_min_m"].isna().any():
        raise ValueError("Existem pontos sem espaço mais próximo identificado após a junção.")

    juncao["n_candidatos_empate"] = juncao.groupby(col_id_ponto)[col_id_espaco].transform("count")

    juncao_ord = juncao.sort_values(
        by=["dist_min_m", col_area_espaco, col_id_espaco],
        ascending=[True, False, True],
    )

    resultado = juncao_ord.drop_duplicates(subset=[col_id_ponto], keep="first")

    if len(resultado) != len(pontos):
        raise ValueError(
            f"Número de resultados ({len(resultado)}) difere do total de pontos ({len(pontos)})."
        )

    resultado = resultado.rename(columns={col_id_espaco: "id_espaco_prox"})
    resultado["dist_min_m"] = resultado["dist_min_m"].astype(float)
    resultado["n_candidatos_empate"] = resultado["n_candidatos_empate"].astype(int)

    ordem_pontos = pontos[[col_id_ponto]].reset_index(drop=True)
    resultado_alinhado = ordem_pontos.merge(
        resultado[[col_id_ponto, "id_espaco_prox", "dist_min_m", "n_candidatos_empate"]],
        on=col_id_ponto,
        how="left",
    )

    return resultado_alinhado


def classificar_faixa(
    dist_m: float | int | Sequence[float] | pd.Series | np.ndarray,
    limiares: tuple[float, float] = config.LIMIARES_DISTANCIA_M,
) -> pd.Categorical:
    """Classifica distâncias em faixas ordenadas conforme limiares metodológicos.

    Categorias:
    - 'ate_400': dist <= 400 m
    - '400_800': 400 m < dist <= 800 m
    - 'acima_800': dist > 800 m

    Levanta ValueError se houver valores nulos (NaN) ou negativos nas distâncias.
    """
    arr = np.asarray(dist_m, dtype=float)

    if np.isnan(arr).any():
        raise ValueError("Distâncias não podem conter valores nulos (NaN).")
    if (arr < 0.0).any():
        raise ValueError("Distâncias não podem ser negativas.")

    l1, l2 = limiares
    if l1 >= l2:
        raise ValueError(f"Limiares devem ser estritamente crescentes: {limiares}.")

    bins = [-np.inf, l1, l2, np.inf]
    labels = list(CATEGORIAS_FAIXAS_DISTANCIA)
    cat = pd.cut(arr, bins=bins, labels=labels, right=True, ordered=True)
    return pd.Categorical(cat, categories=labels, ordered=True)


def resumo_faixas(
    df: pd.DataFrame,
    col_pop: str,
    col_faixa: str,
    rotulos_amigaveis: bool = False,
) -> pd.DataFrame:
    """Gera tabela resumo por faixa de proximidade com totais e proporções.

    Retorna DataFrame com colunas faixa, n_setores, populacao, pct_pop e linha final 'Total'.
    """
    total_setores = len(df)
    total_pop = int(df[col_pop].sum())

    linhas: list[dict[str, Any]] = []
    for faixa in CATEGORIAS_FAIXAS_DISTANCIA:
        mask = df[col_faixa] == faixa
        n_set = int(mask.sum())
        pop = int(df.loc[mask, col_pop].sum())
        pct = round(100.0 * pop / total_pop, 2) if total_pop > 0 else 0.0
        nome_faixa = MAPA_ROTULOS_FAIXAS.get(faixa, faixa) if rotulos_amigaveis else faixa
        linhas.append(
            {
                "faixa": nome_faixa,
                "n_setores": n_set,
                "populacao": pop,
                "pct_pop": pct,
            }
        )

    linhas.append(
        {
            "faixa": "Total",
            "n_setores": total_setores,
            "populacao": total_pop,
            "pct_pop": 100.0 if total_pop > 0 else 0.0,
        }
    )

    return pd.DataFrame(linhas)


def populacao_acima(
    df: pd.DataFrame,
    limiar_m: float,
    col_pop: str,
    col_dist: str,
) -> ResultadoPopulacaoAcima:
    """Calcula o contingente populacional e a proporção acima de determinado limiar de distância.

    Retorna tupla nomeada com numerador, denominador, n_setores_numerador,
    n_setores_denominador e pct.
    """
    mask_acima = df[col_dist] > limiar_m
    numerador = int(df.loc[mask_acima, col_pop].sum())
    denominador = int(df[col_pop].sum())
    n_num = int(mask_acima.sum())
    n_den = len(df)
    pct = round(100.0 * numerador / denominador, 2) if denominador > 0 else 0.0

    return ResultadoPopulacaoAcima(
        numerador=numerador,
        denominador=denominador,
        n_setores_numerador=n_num,
        n_setores_denominador=n_den,
        pct=pct,
    )


def comparar_faixas(
    faixa_base: pd.Series | Sequence[str],
    faixa_alt: pd.Series | Sequence[str],
    populacao: pd.Series | Sequence[int | float],
) -> ResultadoComparacaoFaixas:
    """Compara duas classificações de faixas de proximidade e calcula transições.

    O alinhamento entre as entradas é realizado por posição.
    Retorna tupla nomeada com n_setores_mudaram, populacao_mudou e tabela_transicao.
    Levanta ValueError se as entradas não possuírem o mesmo tamanho.
    """
    if not (len(faixa_base) == len(faixa_alt) == len(populacao)):
        raise ValueError(
            f"As entradas devem ter o mesmo tamanho. Obtido: "
            f"faixa_base={len(faixa_base)}, faixa_alt={len(faixa_alt)}, "
            f"populacao={len(populacao)}."
        )

    s_base = pd.Series(faixa_base).astype(str).reset_index(drop=True)
    s_alt = pd.Series(faixa_alt).astype(str).reset_index(drop=True)
    s_pop = pd.Series(populacao).astype(int).reset_index(drop=True)

    mudou = s_base != s_alt
    n_mudaram = int(mudou.sum())
    pop_mudou = int(s_pop[mudou].sum())

    df_comb = pd.DataFrame({"faixa_base": s_base, "faixa_alt": s_alt, "populacao": s_pop})
    trans = (
        df_comb.groupby(["faixa_base", "faixa_alt"], observed=False)
        .agg(n_setores=("populacao", "count"), populacao=("populacao", "sum"))
        .reset_index()
    )

    return ResultadoComparacaoFaixas(
        n_setores_mudaram=n_mudaram,
        populacao_mudou=pop_mudou,
        tabela_transicao=trans,
    )


def ecdf_ponderada(
    valores: Sequence[float] | np.ndarray | pd.Series,
    pesos: Sequence[float] | np.ndarray | pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula a função de distribuição acumulada empírica (ECDF) ponderada por pesos.

    Retorna tupla (x, y) com valores distintos ordenados e fração acumulada ponderada.
    Valores idênticos têm seus pesos somados. Levanta ValueError para entradas inválidas,
    vazias, com NaN, pesos negativos ou soma total menor ou igual a zero.
    """
    v = np.asarray(valores, dtype=float)
    w = np.asarray(pesos, dtype=float)

    if v.ndim != 1 or w.ndim != 1 or len(v) != len(w):
        raise ValueError("Valores e pesos devem ser unidimensionais e possuir o mesmo tamanho.")
    if len(v) == 0:
        raise ValueError("Entradas não podem ser vazias.")
    if np.isnan(v).any() or np.isnan(w).any():
        raise ValueError("Valores e pesos não podem conter valores NaN.")
    if (w < 0).any():
        raise ValueError("Pesos não podem conter valores negativos.")

    soma_pesos = float(w.sum())
    if soma_pesos <= 0:
        raise ValueError("A soma dos pesos deve ser estritamente maior que zero.")

    df = pd.DataFrame({"v": v, "w": w})
    agrupado = df.groupby("v", sort=True)["w"].sum()
    x = agrupado.index.to_numpy(dtype=float)
    y = (agrupado.cumsum() / soma_pesos).to_numpy(dtype=float)

    return x, y


def cobertura_territorial(
    espacos: gpd.GeoDataFrame,
    limiares: Sequence[float] = (400.0, 800.0),
    area_referencia: Any = None,
    quad_segs: int = 16,
) -> dict[str, ZonaCobertura]:
    """Calcula a cobertura territorial por zonas de distância a partir dos espaços.

    Retorna dicionário com as zonas 'ate_400', '400_800' e 'acima_800', contendo
    a geometria recortada na área de referência e a área em metros quadrados.
    Levanta ValueError se espacos for vazio, sem CRS projetado ou com referência vazia.
    """
    if len(espacos) == 0:
        raise ValueError("O GeoDataFrame de espaços não pode ser vazio.")
    if espacos.crs is None or not espacos.crs.is_projected:
        raise ValueError("O GeoDataFrame de espaços deve possuir um CRS projetado métrico.")
    if area_referencia is None or area_referencia.is_empty:
        raise ValueError("A geometria da área de referência não pode ser vazia.")

    l1 = float(limiares[0])
    l2 = float(limiares[1])

    buf_l1 = espacos.geometry.buffer(l1, quad_segs=quad_segs).union_all()
    buf_l2 = espacos.geometry.buffer(l2, quad_segs=quad_segs).union_all()

    geom_ate_400 = buf_l1.intersection(area_referencia)
    geom_400_800 = (buf_l2.intersection(area_referencia)).difference(geom_ate_400)
    geom_acima_800 = area_referencia.difference(buf_l2)

    return {
        "ate_400": ZonaCobertura(geometria=geom_ate_400, area_m2=float(geom_ate_400.area)),
        "400_800": ZonaCobertura(geometria=geom_400_800, area_m2=float(geom_400_800.area)),
        "acima_800": ZonaCobertura(geometria=geom_acima_800, area_m2=float(geom_acima_800.area)),
    }


def populacao_acima_de_limiares(
    distancias: Sequence[float] | np.ndarray | pd.Series,
    populacoes: Sequence[float] | np.ndarray | pd.Series,
    limiares: Sequence[float] = config.LIMIARES_ESCADA_DISTANCIA_M,
) -> pd.DataFrame:
    """Calcula a população acumulada acima de cada limiar de distância fornecido.

    Retorna DataFrame com colunas limiar_m, populacao, pct e n_setores para distâncias
    estritamente maiores que cada limiar. Levanta ValueError para entradas vazias,
    de tamanhos distintos, com valores negativos ou limiares não estritamente crescentes.
    """
    d = np.asarray(distancias, dtype=float)
    p = np.asarray(populacoes)

    if d.ndim != 1 or p.ndim != 1 or len(d) != len(p):
        raise ValueError(
            "Distâncias e populações devem ser unidimensionais e possuir o mesmo tamanho."
        )
    if len(d) == 0:
        raise ValueError("Entradas não podem ser vazias.")
    if np.isnan(d).any() or np.isnan(p).any():
        raise ValueError("Distâncias e populações não podem conter valores NaN.")
    if (d < 0).any():
        raise ValueError("Distâncias não podem conter valores negativos.")
    if (p < 0).any():
        raise ValueError("Populações não podem conter valores negativos.")

    pop_total = float(p.sum())
    if pop_total <= 0.0:
        raise ValueError("A população total deve ser estritamente maior que zero.")

    lims = [float(x) for x in limiares]
    if len(lims) == 0:
        raise ValueError("A sequência de limiares não pode ser vazia.")

    for i, lim in enumerate(lims):
        if np.isnan(lim) or lim <= 0.0:
            raise ValueError(f"O limiar {lim} deve ser estritamente positivo.")
        if i > 0 and lim <= lims[i - 1]:
            raise ValueError("Os limiares devem ser estritamente crescentes.")

    is_int_pop = np.issubdtype(p.dtype, np.integer)

    linhas: list[dict[str, Any]] = []
    for lim in lims:
        mask = d > lim
        soma_p = p[mask].sum()
        pop = int(round(soma_p)) if is_int_pop else float(soma_p)
        pct = 100.0 * float(soma_p) / pop_total
        n_set = int(mask.sum())
        linhas.append(
            {
                "limiar_m": lim,
                "populacao": pop,
                "pct": pct,
                "n_setores": n_set,
            }
        )

    return pd.DataFrame(linhas)


def setores_fora_da_area_urbana(
    malha_mun: gpd.GeoDataFrame,
    setores_urbanos: gpd.GeoDataFrame,
) -> dict[str, Any]:
    """Identifica setores da malha municipal que ficam fora do conjunto urbano.

    Retorna dicionário com 'n_setores', 'area_m2', 'area_km2' e 'cd_setores'.
    Levanta ValueError se a coluna 'CD_SETOR' não estiver presente nas entradas.
    """
    if "CD_SETOR" not in malha_mun.columns:
        raise ValueError("A malha municipal deve conter a coluna 'CD_SETOR'.")
    if "CD_SETOR" not in setores_urbanos.columns:
        raise ValueError("Os setores urbanos devem conter a coluna 'CD_SETOR'.")

    cds_urbanos = set(setores_urbanos["CD_SETOR"].astype(str))
    mask_fora = ~malha_mun["CD_SETOR"].astype(str).isin(cds_urbanos)
    gdf_fora = malha_mun.loc[mask_fora]

    if gdf_fora.crs and str(gdf_fora.crs) != config.CRS_METRICO:
        gdf_fora = gdf_fora.to_crs(config.CRS_METRICO)

    n_fora = int(len(gdf_fora))
    area_m2 = float(gdf_fora.geometry.area.sum())
    area_km2 = area_m2 / 1e6
    cds_fora = [str(cd) for cd in gdf_fora["CD_SETOR"].tolist()]

    return {
        "n_setores": n_fora,
        "area_m2": area_m2,
        "area_km2": area_km2,
        "cd_setores": cds_fora,
    }



