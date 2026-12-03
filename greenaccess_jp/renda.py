"""Classificação por renda e proximidade a praça ou parque mapeado no OpenStreetMap."""

from __future__ import annotations

import numpy as np
import pandas as pd

from greenaccess_jp import config, indicadores

COL_POP = "pop_total"
COL_SEM_MORADORES = "sem_moradores"
COL_IS_FCU = "is_fcu"
COL_SIGILO_RENDA = "sigilo_renda"
COL_RENDA = "renda_media_resp"
COL_DIST = "dist_min_m"
COL_QUINTIL_RENDA = "quintil_renda"
COL_CLASSE_RENDA_DISTANCIA = "classe_renda_distancia"
COL_PARTE = "parte"
COL_RECORTE = "recorte"
COL_PCT_SETORES = "pct_setores"
COL_PCT_POP = "pct_pop"
COL_PCT_POP_BASE = "pct_pop_base"
COL_RENDA_MIN = "renda_min"
COL_RENDA_MAX = "renda_max"
COL_DIFF_400_PP = "diff_pp_400"
COL_DIFF_800_PP = "diff_pp_800"

(
    COL_N_SETORES,
    COL_POP_BASE,
    COL_POP_ACIMA_400,
    COL_PCT_ACIMA_400,
    COL_POP_ACIMA_800,
    COL_PCT_ACIMA_800,
) = indicadores.COLUNAS_METRICAS

ROTULO_BASE_RENDA = "Base de renda"
ROTULO_SIGILO_RENDA = "Sigilo de renda"
ROTULO_SEM_MORADORES = "Sem moradores"
PARTES_COBERTURA_RENDA = (
    ROTULO_BASE_RENDA,
    ROTULO_SIGILO_RENDA,
    ROTULO_SEM_MORADORES,
)

ROTULO_RENDA_ABAIXO = "renda abaixo da mediana"
ROTULO_RENDA_ACIMA = "renda na mediana ou acima"
ROTULO_DIST_ATE_800 = "até 800 m"
ROTULO_DIST_ACIMA_800 = "acima de 800 m"
SEPARADOR_CLASSE = " · "
CLASSES_RENDA_DISTANCIA = (
    f"{ROTULO_RENDA_ABAIXO}{SEPARADOR_CLASSE}{ROTULO_DIST_ATE_800}",
    f"{ROTULO_RENDA_ABAIXO}{SEPARADOR_CLASSE}{ROTULO_DIST_ACIMA_800}",
    f"{ROTULO_RENDA_ACIMA}{SEPARADOR_CLASSE}{ROTULO_DIST_ATE_800}",
    f"{ROTULO_RENDA_ACIMA}{SEPARADOR_CLASSE}{ROTULO_DIST_ACIMA_800}",
)

NOME_SERIE_DESVIO = "desvio_20_pp"


def _calcular_mascaras_particao(
    df: pd.DataFrame,
    col_sem_moradores: str,
    col_sigilo_renda: str,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    mask_sem = df[col_sem_moradores].astype(bool)
    # Setor sem moradores precede sigilo para garantir partição disjunta.
    mask_sigilo = (~mask_sem) & df[col_sigilo_renda].astype(bool)
    mask_base = (~mask_sem) & (~df[col_sigilo_renda].astype(bool))
    return mask_base, mask_sigilo, mask_sem


def _extrair_mascaras_renda(
    df: pd.DataFrame,
    col_pop: str,
    col_sem_moradores: str,
    col_sigilo_renda: str,
    col_renda: str,
    colunas_extras: tuple[str, ...] = (),
    exigir_pop_global: bool = False,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    for col in (col_pop, col_sem_moradores, col_sigilo_renda, col_renda, *colunas_extras):
        if col not in df.columns:
            raise KeyError(f"Coluna '{col}' ausente no DataFrame.")

    for col_flag in (col_sem_moradores, col_sigilo_renda):
        if df[col_flag].isna().any():
            raise ValueError(f"Coluna '{col_flag}' não pode conter valores nulos.")

    mask_base, mask_sigilo, mask_sem = _calcular_mascaras_particao(
        df, col_sem_moradores=col_sem_moradores, col_sigilo_renda=col_sigilo_renda
    )

    escopo_pop = df[col_pop] if exigir_pop_global else df.loc[mask_base, col_pop]
    if escopo_pop.isna().any():
        raise ValueError(f"Coluna '{col_pop}' contém valores nulos.")
    if (escopo_pop < 0).any():
        raise ValueError(f"Coluna '{col_pop}' contém valores negativos.")

    renda_base = df.loc[mask_base, col_renda]
    if renda_base.isna().any():
        raise ValueError(f"Coluna '{col_renda}' contém valores nulos na base de renda.")
    if not np.isfinite(renda_base.to_numpy(dtype=float)).all():
        raise ValueError(f"Coluna '{col_renda}' contém valores não finitos na base de renda.")

    return mask_base, mask_sigilo, mask_sem


def _agrupar_renda_base(
    df_base: pd.DataFrame,
    col_renda: str,
    col_pop: str,
) -> tuple[pd.Series, bool]:
    if df_base.empty:
        raise ValueError("Base de renda vazia.")
    pop_arr = df_base[col_pop].to_numpy(dtype=float)
    pop_inteira = bool(
        np.issubdtype(df_base[col_pop].dtype, np.integer) or np.all(pop_arr % 1 == 0)
    )
    pop_valores = pop_arr.astype(np.int64) if pop_inteira else pop_arr
    pop_por_renda = (
        pd.Series(pop_valores, index=df_base.index)
        .groupby(df_base[col_renda], sort=True)
        .sum()
    )
    if pop_por_renda.sum() <= 0:
        raise ValueError("Base de renda sem população positiva.")
    return pop_por_renda, pop_inteira


def _mediana_de_grupo(pop_por_renda: pd.Series, pop_inteira: bool) -> float:
    pop_acum = pop_por_renda.cumsum()
    pop_total = pop_por_renda.sum()
    atingiu = (2 * pop_acum) >= pop_total if pop_inteira else pop_acum >= (0.5 * pop_total)
    return float(atingiu[atingiu].index[0])


def _quintis_de_grupo(
    pop_por_renda: pd.Series,
    pop_inteira: bool,
    n_classes: int,
) -> pd.Series:
    pop_total = pop_por_renda.sum()
    pop_depois = pop_por_renda.cumsum()
    pop_antes = pop_depois.shift(1, fill_value=0)
    if pop_inteira:
        # Aritmética inteira evita erro de arredondamento em fronteiras exatas de quintil.
        quintis = (((pop_antes + pop_depois) * n_classes) // (2 * pop_total)) + 1
    else:
        ponto_medio = ((pop_antes + pop_depois) / 2.0) / pop_total
        quintis = np.floor(ponto_medio * n_classes).astype(np.int64) + 1
    return quintis.clip(lower=1, upper=n_classes).astype("int64")


def tabela_cobertura_renda(
    df: pd.DataFrame,
    col_pop: str = COL_POP,
    col_sem_moradores: str = COL_SEM_MORADORES,
    col_sigilo_renda: str = COL_SIGILO_RENDA,
    col_renda: str = COL_RENDA,
) -> pd.DataFrame:
    """Conta setores e pessoas da base de renda, sigilo de renda e sem moradores.

    Retorna DataFrame com colunas parte, n_setores, pop_total, pct_setores e pct_pop (%).
    Levanta KeyError para coluna ausente e ValueError para nulos ou população negativa.
    """
    mask_base, mask_sigilo, mask_sem = _extrair_mascaras_renda(
        df,
        col_pop=col_pop,
        col_sem_moradores=col_sem_moradores,
        col_sigilo_renda=col_sigilo_renda,
        col_renda=col_renda,
        exigir_pop_global=True,
    )
    pop_arr = df[col_pop].to_numpy(dtype=float)
    pop_inteira = bool(
        np.issubdtype(df[col_pop].dtype, np.integer) or np.all(pop_arr % 1 == 0)
    )
    total_setores = len(df)
    total_pop = float(pop_arr.sum())

    partes = (
        (ROTULO_BASE_RENDA, mask_base),
        (ROTULO_SIGILO_RENDA, mask_sigilo),
        (ROTULO_SEM_MORADORES, mask_sem),
    )
    linhas: list[dict[str, object]] = []
    for rotulo, mascara in partes:
        n_setores = int(mascara.sum())
        soma_pop = float(df.loc[mascara, col_pop].sum())
        pop_valor: int | float = int(round(soma_pop)) if pop_inteira else soma_pop
        pct_set = 100.0 * n_setores / total_setores if total_setores > 0 else float("nan")
        pct_pop = 100.0 * soma_pop / total_pop if total_pop > 0 else float("nan")
        linhas.append(
            {
                COL_PARTE: rotulo,
                COL_N_SETORES: n_setores,
                COL_POP: pop_valor,
                COL_PCT_SETORES: pct_set,
                COL_PCT_POP: pct_pop,
            }
        )
    return pd.DataFrame(linhas)


def calcular_mediana_ponderada_renda(
    df: pd.DataFrame,
    col_pop: str = COL_POP,
    col_sem_moradores: str = COL_SEM_MORADORES,
    col_sigilo_renda: str = COL_SIGILO_RENDA,
    col_renda: str = COL_RENDA,
) -> float:
    """Calcula a mediana ponderada por população da renda na base válida.

    Retorna valor em reais (BRL). Levanta KeyError para coluna ausente e ValueError para
    base vazia, população não positiva ou valores nulos na base.
    """
    mask_base, _, _ = _extrair_mascaras_renda(
        df,
        col_pop=col_pop,
        col_sem_moradores=col_sem_moradores,
        col_sigilo_renda=col_sigilo_renda,
        col_renda=col_renda,
    )
    pop_por_renda, pop_inteira = _agrupar_renda_base(
        df.loc[mask_base], col_renda=col_renda, col_pop=col_pop
    )
    return _mediana_de_grupo(pop_por_renda, pop_inteira=pop_inteira)


def _rotular_2x2(rendas: pd.Series, dists: pd.Series, mediana: float) -> list[str]:
    limiar_800 = float(config.LIMIARES_DISTANCIA_M[1])
    classe_renda = np.where(
        rendas.to_numpy(dtype=float) < mediana,
        ROTULO_RENDA_ABAIXO,
        ROTULO_RENDA_ACIMA,
    )
    classe_dist = np.where(
        dists.to_numpy(dtype=float) > limiar_800,
        ROTULO_DIST_ACIMA_800,
        ROTULO_DIST_ATE_800,
    )
    return [f"{rot_r}{SEPARADOR_CLASSE}{rot_d}" for rot_r, rot_d in zip(classe_renda, classe_dist)]


def classificar_setores_renda(
    df: pd.DataFrame,
    col_pop: str = COL_POP,
    col_sem_moradores: str = COL_SEM_MORADORES,
    col_sigilo_renda: str = COL_SIGILO_RENDA,
    col_renda: str = COL_RENDA,
    col_dist: str = COL_DIST,
    n_classes: int = config.N_QUINTIS_RENDA,
) -> pd.DataFrame:
    """Classifica os setores da base em quintis ponderados e na matriz 2x2 renda x distância.

    Retorna cópia do DataFrame de entrada com ``quintil_renda`` (Int64, 1..n_classes) e
    ``classe_renda_distancia`` (texto), ambos vazios fora da base. Levanta KeyError para
    coluna ausente e ValueError para parâmetros ou valores inválidos na base.
    """
    if n_classes < 1:
        raise ValueError("Número de classes deve ser positivo.")

    mask_base, _, _ = _extrair_mascaras_renda(
        df,
        col_pop=col_pop,
        col_sem_moradores=col_sem_moradores,
        col_sigilo_renda=col_sigilo_renda,
        col_renda=col_renda,
        colunas_extras=(col_dist,),
    )
    df_base = df.loc[mask_base]
    dist_base = df_base[col_dist]
    if dist_base.isna().any() or (dist_base < 0).any():
        raise ValueError(f"Coluna '{col_dist}' contém valores nulos ou negativos na base.")
    if not np.isfinite(dist_base.to_numpy(dtype=float)).all():
        raise ValueError(f"Coluna '{col_dist}' contém valores não finitos na base.")

    pop_por_renda, pop_inteira = _agrupar_renda_base(
        df_base, col_renda=col_renda, col_pop=col_pop
    )
    mapa_quintis = _quintis_de_grupo(pop_por_renda, pop_inteira=pop_inteira, n_classes=n_classes)
    mediana = _mediana_de_grupo(pop_por_renda, pop_inteira=pop_inteira)
    classes_base = _rotular_2x2(df_base[col_renda], dist_base, mediana=mediana)

    saida = df.copy()
    quintis = pd.Series(pd.NA, index=df.index, dtype="Int64")
    quintis.loc[mask_base] = df_base[col_renda].map(mapa_quintis).to_numpy(dtype="int64")
    classes = pd.Series(None, index=df.index, dtype="object")
    classes.loc[mask_base] = classes_base

    saida[COL_QUINTIL_RENDA] = quintis
    saida[COL_CLASSE_RENDA_DISTANCIA] = classes
    return saida


def tabela_quintis_renda(
    df: pd.DataFrame,
    col_pop: str = COL_POP,
    col_sem_moradores: str = COL_SEM_MORADORES,
    col_sigilo_renda: str = COL_SIGILO_RENDA,
    col_renda: str = COL_RENDA,
    col_dist: str = COL_DIST,
    n_classes: int = config.N_QUINTIS_RENDA,
) -> pd.DataFrame:
    """Agrega setores, população, extremos de renda e proximidade acima de 400 m e 800 m.

    Retorna DataFrame com n_classes linhas em ordem crescente de quintil, percentuais em %
    e renda mínima/máxima em BRL. Levanta KeyError ou ValueError para dados inválidos.
    """
    df_cls = classificar_setores_renda(
        df,
        col_pop=col_pop,
        col_sem_moradores=col_sem_moradores,
        col_sigilo_renda=col_sigilo_renda,
        col_renda=col_renda,
        col_dist=col_dist,
        n_classes=n_classes,
    )
    mask_base = df_cls[COL_QUINTIL_RENDA].notna()
    df_base = df_cls.loc[
        mask_base,
        list(dict.fromkeys([COL_QUINTIL_RENDA, col_pop, col_renda, col_dist, col_sem_moradores])),
    ].copy()
    df_base[COL_QUINTIL_RENDA] = df_base[COL_QUINTIL_RENDA].astype("int64")

    agrupado = indicadores.agregar_indicadores_proximidade(
        df_base,
        col_pop=col_pop,
        col_grupo=COL_QUINTIL_RENDA,
        col_dist=col_dist,
        col_sem_moradores=col_sem_moradores,
    )
    extremos = (
        df_base.groupby(COL_QUINTIL_RENDA, observed=True)[col_renda]
        .agg(**{COL_RENDA_MIN: "min", COL_RENDA_MAX: "max"})
        .reset_index()
    )
    esqueleto = pd.DataFrame({COL_QUINTIL_RENDA: list(range(1, n_classes + 1))})
    tabela = esqueleto.merge(agrupado, on=COL_QUINTIL_RENDA, how="left").merge(
        extremos, on=COL_QUINTIL_RENDA, how="left"
    )
    tabela[COL_N_SETORES] = tabela[COL_N_SETORES].fillna(0).astype("int64")

    pop_inteira = bool(
        np.issubdtype(df_base[col_pop].dtype, np.integer)
        or np.all(df_base[col_pop].to_numpy(dtype=float) % 1 == 0)
    )
    for col_contagem in (COL_POP_BASE, COL_POP_ACIMA_400, COL_POP_ACIMA_800):
        tabela[col_contagem] = tabela[col_contagem].fillna(0)
        if pop_inteira:
            tabela[col_contagem] = tabela[col_contagem].astype("int64")

    pop_total_base = float(tabela[COL_POP_BASE].sum())
    tabela[COL_PCT_POP_BASE] = (
        100.0 * tabela[COL_POP_BASE].astype(float) / pop_total_base
        if pop_total_base > 0
        else float("nan")
    )
    colunas = [
        COL_QUINTIL_RENDA,
        COL_N_SETORES,
        COL_POP_BASE,
        COL_PCT_POP_BASE,
        COL_RENDA_MIN,
        COL_RENDA_MAX,
        COL_POP_ACIMA_400,
        COL_PCT_ACIMA_400,
        COL_POP_ACIMA_800,
        COL_PCT_ACIMA_800,
    ]
    return tabela[colunas]


def diferenca_q5_q1_pp(
    tabela_quintis: pd.DataFrame,
    n_classes: int = config.N_QUINTIS_RENDA,
) -> dict[str, float]:
    """Calcula a diferença Q5 menos Q1 em pontos percentuais pelos numeradores e denominadores.

    Retorna dicionário com ``diff_pp_400`` e ``diff_pp_800`` em pontos percentuais.
    Levanta KeyError para coluna ausente e ValueError se Q1 ou Q5 estiver ausente ou duplicado.
    """
    for col in (COL_QUINTIL_RENDA, COL_POP_BASE, COL_POP_ACIMA_400, COL_POP_ACIMA_800):
        if col not in tabela_quintis.columns:
            raise KeyError(f"Coluna '{col}' ausente na tabela de quintis.")

    q1_sub = tabela_quintis.loc[tabela_quintis[COL_QUINTIL_RENDA] == 1]
    q5_sub = tabela_quintis.loc[tabela_quintis[COL_QUINTIL_RENDA] == n_classes]
    if len(q1_sub) != 1 or len(q5_sub) != 1:
        raise ValueError("Quintis extremos ausentes ou duplicados na tabela de quintis.")

    q1 = q1_sub.iloc[0]
    q5 = q5_sub.iloc[0]
    den_q1 = float(q1[COL_POP_BASE])
    den_q5 = float(q5[COL_POP_BASE])
    if den_q1 <= 0 or den_q5 <= 0:
        return {COL_DIFF_400_PP: float("nan"), COL_DIFF_800_PP: float("nan")}

    diff_400 = 100.0 * float(q5[COL_POP_ACIMA_400]) / den_q5 - (
        100.0 * float(q1[COL_POP_ACIMA_400]) / den_q1
    )
    diff_800 = 100.0 * float(q5[COL_POP_ACIMA_800]) / den_q5 - (
        100.0 * float(q1[COL_POP_ACIMA_800]) / den_q1
    )
    return {COL_DIFF_400_PP: diff_400, COL_DIFF_800_PP: diff_800}


def tabela_fcu_quintis_renda(
    df: pd.DataFrame,
    col_pop: str = COL_POP,
    col_sem_moradores: str = COL_SEM_MORADORES,
    col_sigilo_renda: str = COL_SIGILO_RENDA,
    col_renda: str = COL_RENDA,
    col_is_fcu: str = COL_IS_FCU,
    col_dist: str = COL_DIST,
    n_classes: int = config.N_QUINTIS_RENDA,
) -> pd.DataFrame:
    """Cruza FCU e demais setores urbanos com os quintis globais de renda da base.

    Retorna DataFrame com 2 * n_classes linhas e métricas acima de 400 m e 800 m (%).
    Levanta KeyError para coluna ausente e ValueError para nulos ou base inválida.
    """
    if col_is_fcu not in df.columns:
        raise KeyError(f"Coluna '{col_is_fcu}' ausente no DataFrame.")
    if df[col_is_fcu].isna().any():
        raise ValueError(f"Coluna '{col_is_fcu}' não pode conter valores nulos.")

    df_cls = classificar_setores_renda(
        df,
        col_pop=col_pop,
        col_sem_moradores=col_sem_moradores,
        col_sigilo_renda=col_sigilo_renda,
        col_renda=col_renda,
        col_dist=col_dist,
        n_classes=n_classes,
    )
    mask_base = df_cls[COL_QUINTIL_RENDA].notna()
    mask_fcu = df_cls[col_is_fcu].astype(bool)
    recortes = (
        (indicadores.ROTULO_FCU, mask_fcu),
        (indicadores.ROTULO_DEMAIS, ~mask_fcu),
    )

    partes: list[pd.DataFrame] = []
    for quintil in range(1, n_classes + 1):
        mask_q = mask_base & (df_cls[COL_QUINTIL_RENDA] == quintil).fillna(False)
        for rotulo, mask_recorte in recortes:
            linha = indicadores.agregar_indicadores_proximidade(
                df_cls,
                col_pop=col_pop,
                mascara_validade=mask_q & mask_recorte,
                col_dist=col_dist,
                col_sem_moradores=col_sem_moradores,
            )
            linha.insert(0, COL_RECORTE, rotulo)
            linha.insert(0, COL_QUINTIL_RENDA, quintil)
            partes.append(linha)
    return pd.concat(partes, ignore_index=True)


def tabela_renda_distancia_2x2(
    df: pd.DataFrame,
    col_pop: str = COL_POP,
    col_sem_moradores: str = COL_SEM_MORADORES,
    col_sigilo_renda: str = COL_SIGILO_RENDA,
    col_renda: str = COL_RENDA,
    col_dist: str = COL_DIST,
) -> pd.DataFrame:
    """Resume setores e pessoas nas quatro classes da matriz 2x2 renda x distância.

    Retorna DataFrame com classe_renda_distancia, n_setores, pop_base e pct_pop_base (%).
    Levanta KeyError para coluna ausente e ValueError para base inválida.
    """
    df_cls = classificar_setores_renda(
        df,
        col_pop=col_pop,
        col_sem_moradores=col_sem_moradores,
        col_sigilo_renda=col_sigilo_renda,
        col_renda=col_renda,
        col_dist=col_dist,
    )
    mask_base = df_cls[COL_CLASSE_RENDA_DISTANCIA].notna()
    partes: list[pd.DataFrame] = []
    for classe in CLASSES_RENDA_DISTANCIA:
        linha = indicadores.agregar_indicadores_proximidade(
            df_cls,
            col_pop=col_pop,
            mascara_validade=mask_base & (df_cls[COL_CLASSE_RENDA_DISTANCIA] == classe),
            col_dist=col_dist,
            col_sem_moradores=col_sem_moradores,
        )[[COL_N_SETORES, COL_POP_BASE]]
        linha.insert(0, COL_CLASSE_RENDA_DISTANCIA, classe)
        partes.append(linha)

    tabela = pd.concat(partes, ignore_index=True)
    pop_total_base = float(tabela[COL_POP_BASE].sum())
    tabela[COL_PCT_POP_BASE] = (
        100.0 * tabela[COL_POP_BASE].astype(float) / pop_total_base
        if pop_total_base > 0
        else float("nan")
    )
    return tabela


def _verificar_metricas_tabela(tabela: pd.DataFrame, nome_tabela: str) -> None:
    for col in indicadores.COLUNAS_METRICAS:
        if col not in tabela.columns:
            raise AssertionError(f"Coluna '{col}' ausente em {nome_tabela}.")
    for _, linha in tabela.iterrows():
        pop_base = float(linha[COL_POP_BASE])
        pop_400 = float(linha[COL_POP_ACIMA_400])
        pop_800 = float(linha[COL_POP_ACIMA_800])
        if float(linha[COL_N_SETORES]) < 0 or pop_base < 0 or pop_400 < 0 or pop_800 < 0:
            raise AssertionError(f"Contagem negativa encontrada em {nome_tabela}.")
        if pop_400 > pop_base or pop_800 > pop_base or pop_800 > pop_400:
            raise AssertionError(f"Numerador maior que o denominador em {nome_tabela}.")
        for col_num, col_pct in (
            (COL_POP_ACIMA_400, COL_PCT_ACIMA_400),
            (COL_POP_ACIMA_800, COL_PCT_ACIMA_800),
        ):
            pct = linha[col_pct]
            if pop_base == 0:
                if not pd.isna(pct):
                    raise AssertionError(
                        f"Percentual deve ser NaN com denominador zero em {nome_tabela}."
                    )
            else:
                calculado = 100.0 * float(linha[col_num]) / pop_base
                if pd.isna(pct) or not np.isclose(float(pct), calculado, rtol=1e-9, atol=1e-9):
                    raise AssertionError(
                        f"Percentual diverge de numerador/denominador em {nome_tabela}."
                    )


def _verificar_tabela_cobertura(
    df: pd.DataFrame,
    tabela_cobertura: pd.DataFrame,
    mask_base: pd.Series,
    mask_sigilo: pd.Series,
    mask_sem: pd.Series,
    col_pop: str,
) -> None:
    for col in (COL_PARTE, COL_N_SETORES, COL_POP):
        if col not in tabela_cobertura.columns:
            raise AssertionError(f"Coluna '{col}' ausente em tabela_cobertura.")
    if len(tabela_cobertura) != len(PARTES_COBERTURA_RENDA):
        raise AssertionError("Número de partes inválido em tabela_cobertura.")

    partes_ref = (
        (ROTULO_BASE_RENDA, mask_base),
        (ROTULO_SIGILO_RENDA, mask_sigilo),
        (ROTULO_SEM_MORADORES, mask_sem),
    )
    for rotulo, mascara in partes_ref:
        sub = tabela_cobertura.loc[tabela_cobertura[COL_PARTE] == rotulo]
        if len(sub) != 1:
            raise AssertionError(f"Parte '{rotulo}' ausente ou duplicada em tabela_cobertura.")
        linha = sub.iloc[0]
        if int(linha[COL_N_SETORES]) != int(mascara.sum()):
            raise AssertionError(f"Contagem de setores inválida para '{rotulo}'.")
        pop_ref = float(df.loc[mascara, col_pop].sum())
        if not np.isclose(float(linha[COL_POP]), pop_ref, rtol=0.0, atol=1e-9):
            raise AssertionError(f"População inválida para '{rotulo}'.")

    if int(tabela_cobertura[COL_N_SETORES].sum()) != len(df):
        raise AssertionError("Soma dos setores das três partes diverge do total.")
    if not np.isclose(
        float(tabela_cobertura[COL_POP].sum()),
        float(df[col_pop].sum()),
        rtol=0.0,
        atol=1e-9,
    ):
        raise AssertionError("Soma da população das três partes diverge do total.")


def _verificar_tabela_quintis(
    df: pd.DataFrame,
    tabela_quintis: pd.DataFrame,
    mask_base: pd.Series,
    col_pop: str,
    col_dist: str,
    n_classes: int,
) -> pd.DataFrame:
    for col in (COL_QUINTIL_RENDA, COL_PCT_POP_BASE, COL_RENDA_MIN, COL_RENDA_MAX):
        if col not in tabela_quintis.columns:
            raise AssertionError(f"Coluna '{col}' ausente em tabela_quintis.")
    _verificar_metricas_tabela(tabela_quintis, "tabela_quintis")

    if len(tabela_quintis) != n_classes or set(tabela_quintis[COL_QUINTIL_RENDA]) != set(
        range(1, n_classes + 1)
    ):
        raise AssertionError("Quintis ausentes ou duplicados em tabela_quintis.")

    n_base_ref = int(mask_base.sum())
    pop_base_ref = float(df.loc[mask_base, col_pop].sum())
    if int(tabela_quintis[COL_N_SETORES].sum()) != n_base_ref:
        raise AssertionError("Setores dos quintis divergem da base.")
    if not np.isclose(float(tabela_quintis[COL_POP_BASE].sum()), pop_base_ref, rtol=0.0, atol=1e-9):
        raise AssertionError("População dos quintis diverge da base.")

    limiar_400, limiar_800 = config.LIMIARES_DISTANCIA_M
    pop_400_ref = float(df.loc[mask_base & (df[col_dist] > limiar_400), col_pop].sum())
    pop_800_ref = float(df.loc[mask_base & (df[col_dist] > limiar_800), col_pop].sum())
    if not np.isclose(
        float(tabela_quintis[COL_POP_ACIMA_400].sum()), pop_400_ref, rtol=0.0, atol=1e-9
    ):
        raise AssertionError("População acima de 400 m nos quintis diverge da base.")
    if not np.isclose(
        float(tabela_quintis[COL_POP_ACIMA_800].sum()), pop_800_ref, rtol=0.0, atol=1e-9
    ):
        raise AssertionError("População acima de 800 m nos quintis diverge da base.")

    tab_ord = tabela_quintis.sort_values(COL_QUINTIL_RENDA)
    renda_max_anterior: float | None = None
    for _, linha in tab_ord.iterrows():
        pct_pop = linha[COL_PCT_POP_BASE]
        if pop_base_ref > 0:
            pct_calc = 100.0 * float(linha[COL_POP_BASE]) / pop_base_ref
            if pd.isna(pct_pop) or not np.isclose(float(pct_pop), pct_calc, rtol=1e-9, atol=1e-9):
                raise AssertionError("Percentual da população da base inválido em tabela_quintis.")
        if int(linha[COL_N_SETORES]) > 0:
            r_min = float(linha[COL_RENDA_MIN])
            r_max = float(linha[COL_RENDA_MAX])
            if np.isnan(r_min) or np.isnan(r_max) or r_min > r_max:
                raise AssertionError("Faixa de renda inválida em tabela_quintis.")
            if renda_max_anterior is not None and r_min <= renda_max_anterior:
                raise AssertionError("Quintis sobrepõem faixas de renda.")
            renda_max_anterior = r_max
    return tab_ord


def _verificar_tabela_fcu_quintis(
    tabela_fcu_quintis: pd.DataFrame,
    tab_ord: pd.DataFrame,
    n_classes: int,
) -> None:
    for col in (COL_QUINTIL_RENDA, COL_RECORTE):
        if col not in tabela_fcu_quintis.columns:
            raise AssertionError(f"Coluna '{col}' ausente em tabela_fcu_quintis.")
    _verificar_metricas_tabela(tabela_fcu_quintis, "tabela_fcu_quintis")

    if len(tabela_fcu_quintis) != 2 * n_classes:
        raise AssertionError("Número de linhas inválido em tabela_fcu_quintis.")

    for _, linha_q in tab_ord.iterrows():
        quintil = int(linha_q[COL_QUINTIL_RENDA])
        sub_q = tabela_fcu_quintis.loc[tabela_fcu_quintis[COL_QUINTIL_RENDA] == quintil]
        sub_fcu = sub_q.loc[sub_q[COL_RECORTE] == indicadores.ROTULO_FCU]
        sub_dem = sub_q.loc[sub_q[COL_RECORTE] == indicadores.ROTULO_DEMAIS]
        if len(sub_fcu) != 1 or len(sub_dem) != 1:
            raise AssertionError(f"FCU/demais ausente ou duplicado no quintil {quintil}.")
        l_fcu = sub_fcu.iloc[0]
        l_dem = sub_dem.iloc[0]
        for col in (COL_N_SETORES, COL_POP_BASE, COL_POP_ACIMA_400, COL_POP_ACIMA_800):
            soma = float(l_fcu[col]) + float(l_dem[col])
            if not np.isclose(soma, float(linha_q[col]), rtol=0.0, atol=1e-9):
                raise AssertionError(f"FCU + demais diverge do quintil {quintil} em '{col}'.")


def verificar_renda(
    df: pd.DataFrame,
    tabela_cobertura: pd.DataFrame,
    tabela_quintis: pd.DataFrame,
    tabela_fcu_quintis: pd.DataFrame,
    df_classificado: pd.DataFrame | None = None,
    tabela_2x2: pd.DataFrame | None = None,
    col_pop: str = COL_POP,
    col_sem_moradores: str = COL_SEM_MORADORES,
    col_sigilo_renda: str = COL_SIGILO_RENDA,
    col_renda: str = COL_RENDA,
    col_is_fcu: str = COL_IS_FCU,
    col_dist: str = COL_DIST,
    n_classes: int = config.N_QUINTIS_RENDA,
) -> pd.Series:
    """Verifica silenciosamente somas, partições, limites, FCU x quintil e nulos da base.

    Retorna Series indexada por quintil com o desvio em pontos percentuais em relação a
    20% (sem levantar erro por ele). Levanta KeyError para coluna ausente em ``df`` e
    AssertionError em caso de inconsistência.
    """
    for col in (col_pop, col_sem_moradores, col_sigilo_renda, col_renda, col_is_fcu, col_dist):
        if col not in df.columns:
            raise KeyError(f"Coluna '{col}' ausente no DataFrame.")

    for col_flag in (col_sem_moradores, col_sigilo_renda, col_is_fcu):
        if df[col_flag].isna().any():
            raise AssertionError(f"Coluna '{col_flag}' contém valores nulos.")
    if df[col_pop].isna().any() or (df[col_pop] < 0).any():
        raise AssertionError(f"Coluna '{col_pop}' inválida.")

    mask_base, mask_sigilo, mask_sem = _calcular_mascaras_particao(
        df, col_sem_moradores=col_sem_moradores, col_sigilo_renda=col_sigilo_renda
    )
    if df.loc[mask_base, col_renda].isna().any():
        raise AssertionError("Base de renda contém valores nulos.")
    if not np.isfinite(df.loc[mask_base, col_renda].to_numpy(dtype=float)).all():
        raise AssertionError("Base de renda contém valores não finitos.")
    if df.loc[mask_base, col_dist].isna().any() or (df.loc[mask_base, col_dist] < 0).any():
        raise AssertionError("Distância inválida na base de renda.")

    _verificar_tabela_cobertura(
        df=df,
        tabela_cobertura=tabela_cobertura,
        mask_base=mask_base,
        mask_sigilo=mask_sigilo,
        mask_sem=mask_sem,
        col_pop=col_pop,
    )
    tab_ord = _verificar_tabela_quintis(
        df=df,
        tabela_quintis=tabela_quintis,
        mask_base=mask_base,
        col_pop=col_pop,
        col_dist=col_dist,
        n_classes=n_classes,
    )
    _verificar_tabela_fcu_quintis(
        tabela_fcu_quintis=tabela_fcu_quintis,
        tab_ord=tab_ord,
        n_classes=n_classes,
    )

    if df_classificado is not None:
        _verificar_camada_classificada(
            df=df,
            df_classificado=df_classificado,
            mask_base=mask_base,
            tab_ord=tab_ord,
            col_pop=col_pop,
            col_renda=col_renda,
            n_classes=n_classes,
            col_dist=col_dist,
        )

    if tabela_2x2 is not None:
        _verificar_tabela_2x2(
            tabela_2x2=tabela_2x2,
            n_base_ref=int(mask_base.sum()),
            pop_base_ref=float(df.loc[mask_base, col_pop].sum()),
        )

    alvo_pct = 100.0 / float(n_classes)
    return pd.Series(
        tab_ord[COL_PCT_POP_BASE].to_numpy(dtype=float) - alvo_pct,
        index=tab_ord[COL_QUINTIL_RENDA].to_numpy(dtype=int),
        name=NOME_SERIE_DESVIO,
    )


def _verificar_camada_classificada(
    df: pd.DataFrame,
    df_classificado: pd.DataFrame,
    mask_base: pd.Series,
    tab_ord: pd.DataFrame,
    col_pop: str,
    col_renda: str,
    col_dist: str,
    n_classes: int,
) -> None:
    if len(df_classificado) != len(df) or not df_classificado.index.equals(df.index):
        raise AssertionError("Camada classificada desalinhada com a entrada.")
    for col in (COL_QUINTIL_RENDA, COL_CLASSE_RENDA_DISTANCIA):
        if col not in df_classificado.columns:
            raise AssertionError(f"Coluna '{col}' ausente na camada classificada.")

    fora_base = ~mask_base
    if df_classificado.loc[fora_base, COL_QUINTIL_RENDA].notna().any():
        raise AssertionError("Quintil preenchido fora da base de renda.")
    if df_classificado.loc[fora_base, COL_CLASSE_RENDA_DISTANCIA].notna().any():
        raise AssertionError("Classe 2x2 preenchida fora da base de renda.")

    q_base = df_classificado.loc[mask_base, COL_QUINTIL_RENDA]
    c_base = df_classificado.loc[mask_base, COL_CLASSE_RENDA_DISTANCIA]
    if q_base.isna().any() or c_base.isna().any():
        raise AssertionError("Setor da base sem classificação.")
    if not set(q_base.astype(int)).issubset(set(range(1, n_classes + 1))):
        raise AssertionError("Quintil fora do intervalo permitido.")
    if not set(c_base).issubset(set(CLASSES_RENDA_DISTANCIA)):
        raise AssertionError("Rótulo inválido na classe 2x2.")

    for _, linha_q in tab_ord.iterrows():
        quintil = int(linha_q[COL_QUINTIL_RENDA])
        sub_mask = mask_base & (df_classificado[COL_QUINTIL_RENDA] == quintil).fillna(False)
        if int(sub_mask.sum()) != int(linha_q[COL_N_SETORES]):
            raise AssertionError(f"Contagem de setores na camada diverge no quintil {quintil}.")
        if not np.isclose(
            float(df.loc[sub_mask, col_pop].sum()),
            float(linha_q[COL_POP_BASE]),
            rtol=0.0,
            atol=1e-9,
        ):
            raise AssertionError(f"População na camada diverge no quintil {quintil}.")

    pop_por_renda, pop_inteira = _agrupar_renda_base(
        df.loc[mask_base], col_renda=col_renda, col_pop=col_pop
    )
    mediana = _mediana_de_grupo(pop_por_renda, pop_inteira=pop_inteira)
    classes_ref = _rotular_2x2(df.loc[mask_base, col_renda], df.loc[mask_base, col_dist], mediana)
    if list(c_base) != classes_ref:
        raise AssertionError("Classe 2x2 diverge da mediana ponderada ou do limiar de 800 m.")


def _verificar_tabela_2x2(
    tabela_2x2: pd.DataFrame,
    n_base_ref: int,
    pop_base_ref: float,
) -> None:
    for col in (COL_CLASSE_RENDA_DISTANCIA, COL_N_SETORES, COL_POP_BASE, COL_PCT_POP_BASE):
        if col not in tabela_2x2.columns:
            raise AssertionError(f"Coluna '{col}' ausente em tabela_2x2.")
    if len(tabela_2x2) != len(CLASSES_RENDA_DISTANCIA) or set(
        tabela_2x2[COL_CLASSE_RENDA_DISTANCIA]
    ) != set(CLASSES_RENDA_DISTANCIA):
        raise AssertionError("Classes ausentes ou duplicadas em tabela_2x2.")
    if (tabela_2x2[COL_N_SETORES] < 0).any() or (tabela_2x2[COL_POP_BASE] < 0).any():
        raise AssertionError("Contagem negativa encontrada em tabela_2x2.")
    if int(tabela_2x2[COL_N_SETORES].sum()) != n_base_ref:
        raise AssertionError("Setores de tabela_2x2 divergem da base.")
    if not np.isclose(float(tabela_2x2[COL_POP_BASE].sum()), pop_base_ref, rtol=0.0, atol=1e-9):
        raise AssertionError("População de tabela_2x2 diverge da base.")
    if pop_base_ref > 0:
        pct_calc = 100.0 * tabela_2x2[COL_POP_BASE].astype(float) / pop_base_ref
        if tabela_2x2[COL_PCT_POP_BASE].isna().any() or not np.allclose(
            tabela_2x2[COL_PCT_POP_BASE].to_numpy(dtype=float),
            pct_calc.to_numpy(dtype=float),
            rtol=1e-9,
            atol=1e-9,
        ):
            raise AssertionError("Percentual da população inválido em tabela_2x2.")
