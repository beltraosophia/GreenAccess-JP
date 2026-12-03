"""Diagnóstico espacial de extremos de distância em relação aos candidatos excluídos."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

from greenaccess_jp import config, indicadores

ORIGEM_POLIGONO_DESCARTADO = "poligono_descartado"
ORIGEM_NO_SEM_POLIGONO = "no_sem_poligono"

COLUNAS_CANDIDATOS: tuple[str, ...] = (
    "id_candidato",
    "origem_candidato",
    "nome",
    "tag_principal",
    "motivo",
    "area_m2",
    "geometry",
)

COLUNAS_PROX_CANDIDATO: tuple[str, ...] = (
    "CD_SETOR",
    "dist_candidato_m",
    "id_candidato",
    "origem_candidato",
    "nome_candidato",
    "tag_candidato",
    "motivo_candidato",
    "area_candidato_m2",
)

COLUNAS_DIAGNOSTICO_BAIRROS: tuple[str, ...] = (
    "NM_BAIRRO",
    "pop_base",
    "n_setores",
    "pop_acima_800",
    "pct_acima_800",
    "dist_max_m",
    "dist_candidato_m",
    "id_candidato",
    "origem_candidato",
    "nome_candidato",
    "tag_candidato",
    "motivo_candidato",
    "area_candidato_m2",
    "pop_acima_800_ate_800_candidato",
    "n_setores_acima_800_ate_800_candidato",
)

COLUNAS_DIAGNOSTICO_SETORES: tuple[str, ...] = (
    "CD_SETOR",
    "NM_BAIRRO",
    "pop_total",
    "dist_min_m",
    "dist_candidato_m",
    "variacao_dist_m",
    "id_candidato",
    "origem_candidato",
    "nome_candidato",
    "tag_candidato",
    "motivo_candidato",
    "area_candidato_m2",
)


def _validar_crs_metrico(gdf: gpd.GeoDataFrame, nome: str) -> None:
    if not isinstance(gdf, gpd.GeoDataFrame):
        raise TypeError(f"{nome} deve ser um GeoDataFrame.")
    crs_esperado = CRS.from_user_input(config.CRS_METRICO)
    if gdf.crs is None or gdf.crs != crs_esperado:
        raise ValueError(f"{nome} deve possuir CRS {config.CRS_METRICO} (recebido: {gdf.crs}).")


def _validar_colunas(df: pd.DataFrame, colunas: Sequence[str], nome: str) -> None:
    for col in colunas:
        if col not in df.columns:
            raise KeyError(f"Coluna '{col}' ausente em {nome}.")


def _converter_inteiro_se_exato(valor: int | float) -> int | float:
    if float(valor).is_integer():
        return int(valor)
    return float(valor)


def _construir_ids_unicos(origens: Sequence[str], brutos: pd.Series) -> list[str]:
    """Gera identificadores únicos preservando valores originais quando já são distintos."""
    bases: list[str] = []
    contagem: dict[str, int] = {}
    for idx, (origem, val) in enumerate(zip(origens, brutos, strict=True)):
        texto = "" if pd.isna(val) else str(val).strip()
        base = texto if texto else f"{origem}#linha_{idx}"
        bases.append(base)
        contagem[base] = contagem.get(base, 0) + 1

    usados: set[str] = set()
    resultado: list[str] = []
    for origem, base in zip(origens, bases, strict=True):
        candidato = base if contagem[base] == 1 else f"{origem}:{base}"
        if candidato in usados or (contagem[base] > 1 and contagem.get(candidato, 0) > 0):
            seq = 1
            while f"{candidato}#{seq}" in usados:
                seq += 1
            candidato = f"{candidato}#{seq}"
        usados.add(candidato)
        resultado.append(candidato)
    return resultado


def unir_candidatos_excluidos(
    descartados: gpd.GeoDataFrame,
    nos: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Une polígonos descartados e nós sem polígono em um único GeoDataFrame em EPSG:31985.

    Preserva todas as linhas com esquema padronizado, área ausente para nós e identificador
    único por candidato. Levanta ValueError se o CRS diferir de EPSG:31985 e KeyError se
    faltar coluna obrigatória.
    """
    _validar_crs_metrico(descartados, "descartados")
    _validar_crs_metrico(nos, "nos")

    _validar_colunas(
        descartados,
        ("osm_uid", "name", "tag_principal", "motivo", "area_m2"),
        "descartados",
    )
    _validar_colunas(nos, ("osm_uid", "name", "motivo"), "nos")
    if "tags_relevantes" in nos.columns:
        col_tag_nos = "tags_relevantes"
    elif "tag_principal" in nos.columns:
        col_tag_nos = "tag_principal"
    else:
        raise KeyError("Coluna 'tags_relevantes' ausente em nos.")

    parte_desc = gpd.GeoDataFrame(
        {
            "origem_candidato": pd.Series(
                [ORIGEM_POLIGONO_DESCARTADO] * len(descartados), dtype="object"
            ),
            "nome": descartados["name"].to_numpy(),
            "tag_principal": descartados["tag_principal"].to_numpy(),
            "motivo": descartados["motivo"].to_numpy(),
            "area_m2": pd.to_numeric(descartados["area_m2"], errors="raise").to_numpy(
                dtype=float
            ),
        },
        geometry=descartados.geometry.to_numpy(),
        crs=config.CRS_METRICO,
    )
    parte_nos = gpd.GeoDataFrame(
        {
            "origem_candidato": pd.Series([ORIGEM_NO_SEM_POLIGONO] * len(nos), dtype="object"),
            "nome": nos["name"].to_numpy(),
            "tag_principal": nos[col_tag_nos].to_numpy(),
            "motivo": nos["motivo"].to_numpy(),
            "area_m2": np.full(len(nos), np.nan, dtype=float),
        },
        geometry=nos.geometry.to_numpy(),
        crs=config.CRS_METRICO,
    )

    unido = gpd.GeoDataFrame(
        pd.concat([parte_desc, parte_nos], ignore_index=True),
        geometry="geometry",
        crs=config.CRS_METRICO,
    )
    brutos = pd.concat(
        [descartados["osm_uid"].reset_index(drop=True), nos["osm_uid"].reset_index(drop=True)],
        ignore_index=True,
    )
    unido["id_candidato"] = pd.Series(
        _construir_ids_unicos(unido["origem_candidato"].tolist(), brutos),
        dtype="object",
    )
    return gpd.GeoDataFrame(
        unido[list(COLUNAS_CANDIDATOS)],
        geometry="geometry",
        crs=config.CRS_METRICO,
    )


def selecionar_bairros_extremos(
    tabela_bairros: pd.DataFrame,
    limiar_pct: float = config.LIMIAR_BAIRRO_EXTREMO_PCT,
    col_pct: str = "pct_acima_800",
) -> pd.DataFrame:
    """Seleciona bairros com percentual acima de 800 m >= limiar, excluindo valores NaN.

    Preserva a ordem e as colunas da tabela de entrada. Levanta KeyError se ``col_pct``
    estiver ausente e ValueError se ``limiar_pct`` estiver fora de [0, 100].
    """
    _validar_colunas(tabela_bairros, [col_pct], "tabela_bairros")
    if pd.isna(limiar_pct) or float(limiar_pct) < 0.0 or float(limiar_pct) > 100.0:
        raise ValueError(f"limiar_pct deve estar entre 0 e 100 (recebido: {limiar_pct}).")
    serie_pct = pd.to_numeric(tabela_bairros[col_pct], errors="raise")
    mask = serie_pct.notna() & (serie_pct >= float(limiar_pct))
    return tabela_bairros.loc[mask].reset_index(drop=True)


def candidato_excluido_mais_proximo_por_setor(
    setores: gpd.GeoDataFrame,
    candidatos: gpd.GeoDataFrame,
    col_id_setor: str = "CD_SETOR",
) -> pd.DataFrame:
    """Calcula a distância euclidiana (m) de x_ponto/y_ponto ao candidato excluído mais próximo.

    Empates são resolvidos por maior área (nó com área ausente perde para polígono) e menor
    identificador. Sem candidatos devolve distância NaN e atributos nulos. Levanta ValueError
    para CRS incompatível, coordenadas nulas ou identificadores duplicados, e KeyError para
    coluna ausente.
    """
    _validar_crs_metrico(setores, "setores")
    _validar_crs_metrico(candidatos, "candidatos")

    _validar_colunas(setores, (col_id_setor, "x_ponto", "y_ponto"), "setores")
    _validar_colunas(
        candidatos,
        ("id_candidato", "origem_candidato", "nome", "tag_principal", "motivo", "area_m2"),
        "candidatos",
    )

    if setores[col_id_setor].isna().any() or setores[col_id_setor].duplicated().any():
        raise ValueError(f"Identificadores inválidos ou duplicados em '{col_id_setor}'.")
    if candidatos["id_candidato"].isna().any() or candidatos["id_candidato"].duplicated().any():
        raise ValueError("Identificadores inválidos ou duplicados em 'id_candidato'.")

    colunas_saida = [col_id_setor, *COLUNAS_PROX_CANDIDATO[1:]]
    if len(setores) == 0:
        vazio = pd.DataFrame(columns=colunas_saida)
        vazio["dist_candidato_m"] = vazio["dist_candidato_m"].astype(float)
        vazio["area_candidato_m2"] = vazio["area_candidato_m2"].astype(float)
        return vazio

    if setores["x_ponto"].isna().any() or setores["y_ponto"].isna().any():
        raise ValueError("Colunas 'x_ponto' e 'y_ponto' não podem conter valores nulos.")

    if len(candidatos) == 0:
        return pd.DataFrame(
            {
                col_id_setor: setores[col_id_setor].to_numpy(),
                "dist_candidato_m": np.full(len(setores), np.nan, dtype=float),
                "id_candidato": pd.Series([None] * len(setores), dtype="object"),
                "origem_candidato": pd.Series([None] * len(setores), dtype="object"),
                "nome_candidato": pd.Series([None] * len(setores), dtype="object"),
                "tag_candidato": pd.Series([None] * len(setores), dtype="object"),
                "motivo_candidato": pd.Series([None] * len(setores), dtype="object"),
                "area_candidato_m2": np.full(len(setores), np.nan, dtype=float),
            }
        )

    if candidatos.geometry.isna().any() or candidatos.geometry.is_empty.any():
        raise ValueError("Geometrias de candidatos não podem ser nulas ou vazias.")

    pontos = gpd.GeoDataFrame(
        {col_id_setor: setores[col_id_setor].to_numpy()},
        geometry=gpd.points_from_xy(setores["x_ponto"], setores["y_ponto"]),
        crs=setores.crs,
    )
    cand_sel = candidatos[
        [
            "id_candidato",
            "origem_candidato",
            "nome",
            "tag_principal",
            "motivo",
            "area_m2",
            candidatos.geometry.name,
        ]
    ].copy()

    juncao = gpd.sjoin_nearest(
        pontos,
        cand_sel,
        how="left",
        distance_col="dist_candidato_m",
    )
    if juncao["dist_candidato_m"].isna().any():
        raise ValueError("Existem setores sem distância calculada após a junção espacial.")

    juncao_ord = juncao.sort_values(
        by=["dist_candidato_m", "area_m2", "id_candidato"],
        ascending=[True, False, True],
        na_position="last",
        kind="mergesort",
    )
    dedup = juncao_ord.drop_duplicates(subset=[col_id_setor], keep="first").rename(
        columns={
            "nome": "nome_candidato",
            "tag_principal": "tag_candidato",
            "motivo": "motivo_candidato",
            "area_m2": "area_candidato_m2",
        }
    )

    ordem = setores[[col_id_setor]].reset_index(drop=True)
    resultado = ordem.merge(dedup[colunas_saida], on=col_id_setor, how="left")
    resultado["dist_candidato_m"] = resultado["dist_candidato_m"].astype(float)
    resultado["area_candidato_m2"] = resultado["area_candidato_m2"].astype(float)
    return resultado[colunas_saida]


def _filtrar_bairro(df: pd.DataFrame, col_bairro: str, bairro: Any) -> pd.DataFrame:
    if pd.isna(bairro):
        return df.loc[df[col_bairro].isna()]
    return df.loc[df[col_bairro] == bairro]


def diagnostico_extremos(
    setores: gpd.GeoDataFrame,
    candidatos: gpd.GeoDataFrame,
    limiar_pct: float = config.LIMIAR_BAIRRO_EXTREMO_PCT,
    n_setores: int = config.N_SETORES_DIAGNOSTICO,
    col_id_setor: str = "CD_SETOR",
    col_bairro: str = "NM_BAIRRO",
    col_pop: str = "pop_total",
    col_dist: str = "dist_min_m",
    col_sem_moradores: str = "sem_moradores",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gera tabelas de diagnóstico por bairro extremo e pelos N setores mais distantes.

    Considera apenas setores com moradores. Devolve ``(tabela_bairros, tabela_setores)`` com
    atributos literais do candidato excluído mais próximo e distâncias em metros. Levanta
    ValueError para parâmetros ou CRS inválidos e KeyError para coluna ausente.
    """
    _validar_crs_metrico(setores, "setores")
    _validar_crs_metrico(candidatos, "candidatos")
    if n_setores < 0:
        raise ValueError(f"n_setores não pode ser negativo (recebido: {n_setores}).")

    _validar_colunas(
        setores,
        (col_id_setor, col_bairro, col_pop, col_dist, col_sem_moradores, "x_ponto", "y_ponto"),
        "setores",
    )

    tabela_bairros = indicadores.tabela_indicadores_bairros(
        setores,
        col_bairro=col_bairro,
        col_pop=col_pop,
        col_dist=col_dist,
        col_sem_moradores=col_sem_moradores,
    )
    bairros_extremos = selecionar_bairros_extremos(tabela_bairros, limiar_pct=limiar_pct)

    setores_hab = setores.loc[~setores[col_sem_moradores].astype(bool)].copy()
    prox_cand = candidato_excluido_mais_proximo_por_setor(
        setores_hab,
        candidatos,
        col_id_setor=col_id_setor,
    )
    base_hab = setores_hab[[col_id_setor, col_bairro, col_pop, col_dist]].merge(
        prox_cand,
        on=col_id_setor,
        how="left",
        validate="one_to_one",
    )

    limiar_800 = float(config.LIMIARES_DISTANCIA_M[1])
    registros_bairros: list[dict[str, Any]] = []
    for _, linha_bairro in bairros_extremos.iterrows():
        bairro = linha_bairro[col_bairro]
        sub = _filtrar_bairro(base_hab, col_bairro, bairro)
        if len(candidatos) == 0:
            dist_cand = float("nan")
            id_cand = None
            orig_cand = None
            nome_cand = None
            tag_cand = None
            motivo_cand = None
            area_cand = float("nan")
        else:
            cand_ord = sub.sort_values(
                by=["dist_candidato_m", "area_candidato_m2", "id_candidato"],
                ascending=[True, False, True],
                na_position="last",
                kind="mergesort",
            )
            vencedor = cand_ord.iloc[0]
            dist_cand = float(vencedor["dist_candidato_m"])
            id_cand = vencedor["id_candidato"]
            orig_cand = vencedor["origem_candidato"]
            nome_cand = vencedor["nome_candidato"]
            tag_cand = vencedor["tag_candidato"]
            motivo_cand = vencedor["motivo_candidato"]
            area_cand = float(vencedor["area_candidato_m2"])

        mask_sobrep = (
            (sub[col_dist] > limiar_800)
            & sub["dist_candidato_m"].notna()
            & (sub["dist_candidato_m"] <= limiar_800)
        )
        pop_sobrep = _converter_inteiro_se_exato(sub.loc[mask_sobrep, col_pop].sum())
        registros_bairros.append(
            {
                col_bairro: bairro,
                "pop_base": linha_bairro["pop_base"],
                "n_setores": int(linha_bairro["n_setores"]),
                "pop_acima_800": linha_bairro["pop_acima_800"],
                "pct_acima_800": float(linha_bairro["pct_acima_800"]),
                "dist_max_m": float(sub[col_dist].max()),
                "dist_candidato_m": dist_cand,
                "id_candidato": id_cand,
                "origem_candidato": orig_cand,
                "nome_candidato": nome_cand,
                "tag_candidato": tag_cand,
                "motivo_candidato": motivo_cand,
                "area_candidato_m2": area_cand,
                "pop_acima_800_ate_800_candidato": pop_sobrep,
                "n_setores_acima_800_ate_800_candidato": int(mask_sobrep.sum()),
            }
        )

    cols_bairros = [col_bairro, *COLUNAS_DIAGNOSTICO_BAIRROS[1:]]
    if registros_bairros:
        df_bairros = pd.DataFrame(registros_bairros)[cols_bairros]
    else:
        df_bairros = pd.DataFrame(columns=cols_bairros)

    base_ord = base_hab.assign(_cd_ordem=base_hab[col_id_setor].astype(str)).sort_values(
        by=[col_dist, col_pop, "_cd_ordem"],
        ascending=[False, False, True],
        kind="mergesort",
    )
    top_setores = base_ord.head(n_setores).drop(columns=["_cd_ordem"]).reset_index(drop=True)
    top_setores["variacao_dist_m"] = (
        top_setores[col_dist].astype(float) - top_setores["dist_candidato_m"].astype(float)
    )
    cols_setores = [
        col_id_setor,
        col_bairro,
        col_pop,
        col_dist,
        "dist_candidato_m",
        "variacao_dist_m",
        "id_candidato",
        "origem_candidato",
        "nome_candidato",
        "tag_candidato",
        "motivo_candidato",
        "area_candidato_m2",
    ]
    df_setores = top_setores[cols_setores].reset_index(drop=True)
    return df_bairros, df_setores


def _distancia_forca_bruta_ponto(
    x: float,
    y: float,
    geoms_candidatos: Sequence[BaseGeometry],
) -> float:
    if not geoms_candidatos:
        return float("nan")
    ponto = Point(float(x), float(y))
    return min(float(ponto.distance(geom)) for geom in geoms_candidatos)


def _chave_bairro(valor: Any) -> tuple[bool, Any]:
    return (bool(pd.isna(valor)), None if pd.isna(valor) else valor)


def _chave_desempate_candidato(area_m2: Any, id_candidato: Any) -> tuple[bool, float, Any]:
    area_nula = bool(pd.isna(area_m2))
    return (area_nula, 0.0 if area_nula else -float(area_m2), id_candidato)


def _valores_iguais(val_a: Any, val_b: Any, numerico: bool = False) -> bool:
    nulo_a = bool(pd.isna(val_a))
    nulo_b = bool(pd.isna(val_b))
    if nulo_a or nulo_b:
        return nulo_a and nulo_b
    if numerico:
        try:
            return bool(np.isclose(float(val_a), float(val_b), rtol=1e-9, atol=1e-9))
        except (TypeError, ValueError):
            return False
    return bool(val_a == val_b)


def _verificar_candidato_linha(
    linha: pd.Series,
    dists_por_candidato: Sequence[float],
    d_min: float,
    registros_cand: Sequence[dict[str, Any]],
    mapa_cand: dict[Any, dict[str, Any]],
    contexto: str,
) -> None:
    id_dev = linha["id_candidato"]
    if not registros_cand:
        if pd.notna(id_dev):
            raise AssertionError(f"id_candidato deveria ser nulo sem candidatos ({contexto}).")
        return

    if pd.isna(id_dev):
        raise AssertionError(f"id_candidato nulo com candidatos disponíveis ({contexto}).")
    if id_dev not in mapa_cand:
        raise AssertionError(f"Candidato '{id_dev}' inexistente ({contexto}).")

    empatados = [
        cand
        for cand, dist in zip(registros_cand, dists_por_candidato, strict=True)
        if np.isclose(dist, d_min, rtol=1e-9, atol=1e-9)
    ]
    esperado = min(
        empatados,
        key=lambda c: _chave_desempate_candidato(c["area_m2"], c["id_candidato"]),
    )
    if id_dev != esperado["id_candidato"]:
        raise AssertionError(
            f"Candidato '{id_dev}' diverge de '{esperado['id_candidato']}' ({contexto})."
        )

    orig = mapa_cand[id_dev]
    pares_cols = (
        ("origem_candidato", "origem_candidato", False),
        ("nome_candidato", "nome", False),
        ("tag_candidato", "tag_principal", False),
        ("motivo_candidato", "motivo", False),
        ("area_candidato_m2", "area_m2", True),
    )
    for col_tab, col_orig, numerico in pares_cols:
        if not _valores_iguais(linha[col_tab], orig[col_orig], numerico=numerico):
            raise AssertionError(f"Atributo '{col_tab}' diverge para '{id_dev}' ({contexto}).")


def verificar_diagnostico(
    setores: gpd.GeoDataFrame,
    candidatos: gpd.GeoDataFrame,
    tabela_bairros_extremos: pd.DataFrame,
    tabela_setores_extremos: pd.DataFrame,
    limiar_pct: float = config.LIMIAR_BAIRRO_EXTREMO_PCT,
    n_setores: int = config.N_SETORES_DIAGNOSTICO,
    dist_por_setor: pd.DataFrame | None = None,
    col_id_setor: str = "CD_SETOR",
    col_bairro: str = "NM_BAIRRO",
    col_pop: str = "pop_total",
    col_dist: str = "dist_min_m",
    col_sem_moradores: str = "sem_moradores",
) -> None:
    """Verifica silenciosamente tabelas de diagnóstico e distâncias por força bruta com Shapely.

    Levanta AssertionError com mensagem curta em caso de inconsistência.
    """
    cols_bairros_req = (
        col_bairro,
        "pop_acima_800",
        "pct_acima_800",
        "n_setores",
        "dist_candidato_m",
        "id_candidato",
        "origem_candidato",
        "nome_candidato",
        "tag_candidato",
        "motivo_candidato",
        "area_candidato_m2",
        "pop_acima_800_ate_800_candidato",
        "n_setores_acima_800_ate_800_candidato",
    )
    for col in cols_bairros_req:
        if col not in tabela_bairros_extremos.columns:
            raise AssertionError(f"Coluna '{col}' ausente na tabela de bairros extremos.")

    cols_setores_req = (
        col_id_setor,
        col_dist,
        "dist_candidato_m",
        "variacao_dist_m",
        "id_candidato",
        "origem_candidato",
        "nome_candidato",
        "tag_candidato",
        "motivo_candidato",
        "area_candidato_m2",
    )
    for col in cols_setores_req:
        if col not in tabela_setores_extremos.columns:
            raise AssertionError(f"Coluna '{col}' ausente na tabela de setores extremos.")

    cols_cand_req = (
        "id_candidato",
        "origem_candidato",
        "nome",
        "tag_principal",
        "motivo",
        "area_m2",
    )
    for col in cols_cand_req:
        if col not in candidatos.columns:
            raise AssertionError(f"Coluna '{col}' ausente na camada de candidatos.")

    todos_bairros = indicadores.tabela_indicadores_bairros(
        setores,
        col_bairro=col_bairro,
        col_pop=col_pop,
        col_dist=col_dist,
        col_sem_moradores=col_sem_moradores,
    )
    bairros_esp = todos_bairros.loc[
        todos_bairros["pct_acima_800"].notna()
        & (todos_bairros["pct_acima_800"] >= float(limiar_pct))
    ]
    chaves_dev = [_chave_bairro(v) for v in tabela_bairros_extremos[col_bairro]]
    chaves_esp = [_chave_bairro(v) for v in bairros_esp[col_bairro]]
    if len(chaves_dev) != len(set(chaves_dev)):
        raise AssertionError("Bairro duplicado na tabela de bairros extremos.")
    if set(chaves_dev) != set(chaves_esp):
        raise AssertionError("Conjunto de bairros extremos diverge do limiar especificado.")

    for _, linha in tabela_bairros_extremos.iterrows():
        pct = linha["pct_acima_800"]
        if pd.isna(pct) or float(pct) < float(limiar_pct):
            raise AssertionError("Bairro devolvido abaixo do limiar percentual.")
        pop_800 = float(linha["pop_acima_800"])
        pop_sobrep = float(linha["pop_acima_800_ate_800_candidato"])
        n_sobrep = int(linha["n_setores_acima_800_ate_800_candidato"])
        if pop_sobrep < 0 or pop_sobrep > pop_800:
            raise AssertionError(
                "População até 800 m de candidato excede população acima de 800 m."
            )
        if n_sobrep < 0 or n_sobrep > int(linha["n_setores"]):
            raise AssertionError("Contagem de setores até 800 m de candidato inválida.")

    setores_hab = setores.loc[~setores[col_sem_moradores].astype(bool)].copy()
    esperados_top = (
        setores_hab.assign(_cd_ordem=setores_hab[col_id_setor].astype(str))
        .sort_values(
            by=[col_dist, col_pop, "_cd_ordem"],
            ascending=[False, False, True],
            kind="mergesort",
        )
        .head(n_setores)
    )
    if tabela_setores_extremos[col_id_setor].tolist() != esperados_top[col_id_setor].tolist():
        raise AssertionError("Setores da tabela divergem dos N mais distantes com moradores.")

    geoms_cand = list(candidatos.geometry)
    registros_cand = [
        {
            "id_candidato": row["id_candidato"],
            "origem_candidato": row["origem_candidato"],
            "nome": row["nome"],
            "tag_principal": row["tag_principal"],
            "motivo": row["motivo"],
            "area_m2": row["area_m2"],
        }
        for _, row in candidatos.iterrows()
    ]
    if any(pd.isna(c["id_candidato"]) for c in registros_cand):
        raise AssertionError("Identificador nulo na camada de candidatos.")
    mapa_cand = {c["id_candidato"]: c for c in registros_cand}
    if len(mapa_cand) != len(registros_cand):
        raise AssertionError("Identificadores duplicados na camada de candidatos.")

    mapa_setor = {
        row[col_id_setor]: (
            float(row["x_ponto"]),
            float(row["y_ponto"]),
            bool(row[col_sem_moradores]),
            float(row[col_dist]) if pd.notna(row[col_dist]) else float("nan"),
        )
        for _, row in setores.iterrows()
    }

    for _, linha in tabela_setores_extremos.iterrows():
        cd = linha[col_id_setor]
        if cd not in mapa_setor:
            raise AssertionError(f"Setor '{cd}' ausente na camada de setores.")
        x, y, sem_mor, dist_inv = mapa_setor[cd]
        if sem_mor:
            raise AssertionError(f"Setor sem moradores '{cd}' presente na tabela.")
        ponto = Point(x, y)
        dists_cand = [float(ponto.distance(geom)) for geom in geoms_cand]
        d_bruta = min(dists_cand) if dists_cand else float("nan")
        d_dev = linha["dist_candidato_m"]
        var_dev = linha["variacao_dist_m"]
        if not geoms_cand:
            if not pd.isna(d_dev) or not pd.isna(var_dev):
                raise AssertionError("Distância deveria ser NaN sem candidatos.")
        else:
            if pd.isna(d_dev) or float(d_dev) < 0.0:
                raise AssertionError("Distância ao candidato inválida ou negativa.")
            if not np.isclose(float(d_dev), d_bruta, rtol=1e-9, atol=1e-9):
                raise AssertionError(f"Distância do setor '{cd}' diverge da força bruta.")
            if not np.isclose(float(var_dev), dist_inv - float(d_dev), rtol=1e-9, atol=1e-9):
                raise AssertionError(f"Variação de distância inconsistente no setor '{cd}'.")
        _verificar_candidato_linha(
            linha,
            dists_cand,
            d_bruta,
            registros_cand,
            mapa_cand,
            f"setor '{cd}'",
        )

    limiar_800 = float(config.LIMIARES_DISTANCIA_M[1])
    for _, linha in tabela_bairros_extremos.iterrows():
        bairro = linha[col_bairro]
        sub_hab = _filtrar_bairro(setores_hab, col_bairro, bairro)
        dists_matriz = [
            [
                float(Point(float(r["x_ponto"]), float(r["y_ponto"])).distance(geom))
                for geom in geoms_cand
            ]
            for _, r in sub_hab.iterrows()
        ]
        dists_brutas = [min(ds) for ds in dists_matriz] if geoms_cand else []
        dists_cand_bairro = (
            [min(ds[idx] for ds in dists_matriz) for idx in range(len(geoms_cand))]
            if geoms_cand and dists_matriz
            else []
        )
        d_min_bairro = min(dists_cand_bairro) if dists_cand_bairro else float("nan")
        d_dev = linha["dist_candidato_m"]
        if not geoms_cand:
            if not pd.isna(d_dev):
                raise AssertionError("Distância do bairro deveria ser NaN sem candidatos.")
            if float(linha["pop_acima_800_ate_800_candidato"]) != 0.0:
                raise AssertionError(
                    "População próxima a candidato deveria ser zero sem candidatos."
                )
        else:
            if not dists_matriz:
                raise AssertionError(f"Bairro '{bairro}' sem setores com moradores.")
            if pd.isna(d_dev) or float(d_dev) < 0.0:
                raise AssertionError("Distância do bairro ao candidato inválida ou negativa.")
            if not np.isclose(float(d_dev), d_min_bairro, rtol=1e-9, atol=1e-9):
                raise AssertionError(f"Distância do bairro '{bairro}' diverge da força bruta.")
            pops = sub_hab[col_pop].to_numpy(dtype=float)
            dists_inv = sub_hab[col_dist].to_numpy(dtype=float)
            mask_bruta = (dists_inv > limiar_800) & (np.asarray(dists_brutas) <= limiar_800)
            if not np.isclose(
                float(linha["pop_acima_800_ate_800_candidato"]),
                float(pops[mask_bruta].sum()),
                rtol=1e-9,
                atol=1e-9,
            ):
                raise AssertionError(f"População próxima a candidato diverge em '{bairro}'.")
        _verificar_candidato_linha(
            linha,
            dists_cand_bairro,
            d_min_bairro,
            registros_cand,
            mapa_cand,
            f"bairro '{bairro}'",
        )

    if dist_por_setor is not None:
        if (
            "dist_candidato_m" not in dist_por_setor.columns
            or col_id_setor not in dist_por_setor.columns
        ):
            raise AssertionError("dist_por_setor sem colunas obrigatórias.")
        for _, linha in dist_por_setor.iterrows():
            cd = linha[col_id_setor]
            x, y, _, _ = mapa_setor[cd]
            d_bruta = _distancia_forca_bruta_ponto(x, y, geoms_cand)
            d_dev = linha["dist_candidato_m"]
            if not geoms_cand:
                if not pd.isna(d_dev):
                    raise AssertionError("dist_candidato_m deveria ser NaN sem candidatos.")
            else:
                if pd.isna(d_dev) or float(d_dev) < 0.0:
                    raise AssertionError("dist_candidato_m negativa ou nula.")
                if not np.isclose(float(d_dev), d_bruta, rtol=1e-9, atol=1e-9):
                    raise AssertionError(f"Distância do setor '{cd}' diverge da força bruta.")
