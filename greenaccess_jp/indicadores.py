"""Indicadores de proximidade a praça ou parque mapeado no OpenStreetMap por recorte e bairro."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from greenaccess_jp import config, proximidade

ROTULO_TOTAL = "Total"
ROTULO_0_14 = "0–14 anos"
ROTULO_60_MAIS = "60+ anos"
ROTULO_FCU = "FCU"
ROTULO_DEMAIS = "Demais setores urbanos"

COLUNAS_METRICAS = (
    "n_setores",
    "pop_base",
    "pop_acima_400",
    "pct_acima_400",
    "pop_acima_800",
    "pct_acima_800",
)


def _validar_colunas(df: pd.DataFrame, colunas: Sequence[str]) -> None:
    for col in colunas:
        if col not in df.columns:
            raise KeyError(f"Coluna '{col}' ausente no DataFrame.")


def _normalizar_mascara(
    df: pd.DataFrame,
    mascara: pd.Series | Sequence[bool] | np.ndarray | None,
) -> pd.Series:
    if mascara is None:
        return pd.Series(True, index=df.index, dtype=bool)
    if isinstance(mascara, pd.Series):
        if len(mascara) != len(df) or not mascara.index.equals(df.index):
            raise ValueError("A máscara de validade deve estar alinhada ao índice do DataFrame.")
        serie = mascara
    else:
        arr = np.asarray(mascara)
        if arr.ndim != 1 or len(arr) != len(df):
            raise ValueError("A máscara de validade deve ser 1D com o mesmo tamanho do DataFrame.")
        serie = pd.Series(arr, index=df.index)
    if serie.isna().any():
        raise ValueError("A máscara de validade não pode conter valores nulos.")
    return serie.astype(bool)


def _converter_inteiro_se_exato(valor: int | float) -> int | float:
    if isinstance(valor, (int, np.integer)):
        return int(valor)
    valor_f = float(valor)
    return int(round(valor_f)) if valor_f.is_integer() else valor_f


def _calcular_percentual(numerador: int | float, denominador: int | float) -> float:
    return 100.0 * float(numerador) / float(denominador) if denominador > 0 else float("nan")


def agregar_indicadores_proximidade(
    df: pd.DataFrame,
    col_pop: str,
    mascara_validade: pd.Series | Sequence[bool] | np.ndarray | None = None,
    col_grupo: str | None = None,
    col_dist: str = "dist_min_m",
    col_sem_moradores: str = "sem_moradores",
) -> pd.DataFrame:
    """Agrega setores e população acima de 400 m e 800 m sobre setores com moradores.

    Exclui sempre setores com ``sem_moradores`` verdadeiro, mesmo se incluídos pela máscara.
    Percentuais usam numeradores e denominadores sem arredondamento e retornam NaN quando
    o denominador é zero. Levanta KeyError para coluna ausente e ValueError para nulos ou
    valores inválidos na máscara, população ou distância dos setores válidos.
    """
    colunas_req = [col_pop, col_dist, col_sem_moradores]
    if col_grupo is not None:
        colunas_req.append(col_grupo)
    _validar_colunas(df, colunas_req)

    if df[col_sem_moradores].isna().any():
        raise ValueError(f"Coluna '{col_sem_moradores}' não pode conter valores nulos.")

    mascara_val = _normalizar_mascara(df, mascara_validade)
    mask_base = (~df[col_sem_moradores].astype(bool)) & mascara_val
    df_base = df.loc[mask_base]

    if df_base.empty:
        if col_grupo is None:
            return pd.DataFrame(
                [
                    {
                        "n_setores": 0,
                        "pop_base": 0,
                        "pop_acima_400": 0,
                        "pct_acima_400": float("nan"),
                        "pop_acima_800": 0,
                        "pct_acima_800": float("nan"),
                    }
                ]
            )
        return pd.DataFrame(columns=[col_grupo, *COLUNAS_METRICAS])

    if df_base[col_pop].isna().any():
        raise ValueError(f"Coluna '{col_pop}' contém valores nulos nos setores válidos.")
    if (df_base[col_pop] < 0).any():
        raise ValueError(f"Coluna '{col_pop}' contém valores negativos.")

    faixas = proximidade.classificar_faixa(
        df_base[col_dist], limiares=config.LIMIARES_DISTANCIA_M
    )
    cat_ate_400, _, cat_acima_800 = proximidade.CATEGORIAS_FAIXAS_DISTANCIA
    acima_400 = np.asarray(faixas != cat_ate_400, dtype=bool)
    acima_800 = np.asarray(faixas == cat_acima_800, dtype=bool)

    pop_arr = df_base[col_pop].to_numpy(dtype=float)
    pop_eh_inteira = bool(
        np.issubdtype(df_base[col_pop].dtype, np.integer) or np.all(pop_arr % 1 == 0)
    )

    if col_grupo is None:
        pop_base = _converter_inteiro_se_exato(pop_arr.sum())
        pop_400 = _converter_inteiro_se_exato(pop_arr[acima_400].sum())
        pop_800 = _converter_inteiro_se_exato(pop_arr[acima_800].sum())
        return pd.DataFrame(
            [
                {
                    "n_setores": int(len(df_base)),
                    "pop_base": pop_base,
                    "pop_acima_400": pop_400,
                    "pct_acima_400": _calcular_percentual(pop_400, pop_base),
                    "pop_acima_800": pop_800,
                    "pct_acima_800": _calcular_percentual(pop_800, pop_base),
                }
            ]
        )

    pop_serie = pop_arr.astype(np.int64) if pop_eh_inteira else pop_arr
    df_tmp = pd.DataFrame(
        {
            col_grupo: df_base[col_grupo].to_numpy(),
            "pop_base": pop_serie,
            "pop_acima_400": np.where(acima_400, pop_serie, 0),
            "pop_acima_800": np.where(acima_800, pop_serie, 0),
        }
    )
    agrupado = (
        df_tmp.groupby(col_grupo, dropna=False, observed=True, sort=False)
        .agg(
            n_setores=("pop_base", "size"),
            pop_base=("pop_base", "sum"),
            pop_acima_400=("pop_acima_400", "sum"),
            pop_acima_800=("pop_acima_800", "sum"),
        )
        .reset_index()
    )
    agrupado["pct_acima_400"] = np.where(
        agrupado["pop_base"] > 0,
        100.0 * agrupado["pop_acima_400"] / agrupado["pop_base"],
        np.nan,
    )
    agrupado["pct_acima_800"] = np.where(
        agrupado["pop_base"] > 0,
        100.0 * agrupado["pop_acima_800"] / agrupado["pop_base"],
        np.nan,
    )
    return agrupado[[col_grupo, *COLUNAS_METRICAS]]


def tabela_indicadores_recortes(
    df: pd.DataFrame,
    col_pop_total: str = "pop_total",
    col_pop_0_14: str = "pop_0_14",
    col_sigilo_0_14: str = "sigilo_0_14",
    col_pop_60_mais: str = "pop_60_mais",
    col_sigilo_60_mais: str = "sigilo_60_mais",
    col_is_fcu: str = "is_fcu",
    col_dist: str = "dist_min_m",
    col_sem_moradores: str = "sem_moradores",
) -> pd.DataFrame:
    """Monta a tabela de indicadores na ordem: total, 0–14 anos, 60+ anos, FCU e demais.

    Os grupos etários excluem setores sob sigilo do numerador e do denominador sem imputação;
    total, FCU e demais setores urbanos agregam ``pop_total`` nos setores com moradores.
    """
    _validar_colunas(
        df,
        [
            col_pop_total,
            col_pop_0_14,
            col_sigilo_0_14,
            col_pop_60_mais,
            col_sigilo_60_mais,
            col_is_fcu,
            col_dist,
            col_sem_moradores,
        ],
    )
    for col_flag in (col_sigilo_0_14, col_sigilo_60_mais, col_is_fcu):
        if df[col_flag].isna().any():
            raise ValueError(f"Coluna '{col_flag}' não pode conter valores nulos.")

    recortes = (
        (ROTULO_TOTAL, col_pop_total, None),
        (ROTULO_0_14, col_pop_0_14, ~df[col_sigilo_0_14].astype(bool)),
        (ROTULO_60_MAIS, col_pop_60_mais, ~df[col_sigilo_60_mais].astype(bool)),
        (ROTULO_FCU, col_pop_total, df[col_is_fcu].astype(bool)),
        (ROTULO_DEMAIS, col_pop_total, ~df[col_is_fcu].astype(bool)),
    )
    partes: list[pd.DataFrame] = []
    for rotulo, col_pop, mascara in recortes:
        linha = agregar_indicadores_proximidade(
            df,
            col_pop=col_pop,
            mascara_validade=mascara,
            col_dist=col_dist,
            col_sem_moradores=col_sem_moradores,
        )
        linha.insert(0, "recorte", rotulo)
        partes.append(linha)
    return pd.concat(partes, ignore_index=True)


def tabela_indicadores_bairros(
    df: pd.DataFrame,
    col_bairro: str = "NM_BAIRRO",
    col_pop: str = "pop_total",
    col_dist: str = "dist_min_m",
    col_sem_moradores: str = "sem_moradores",
) -> pd.DataFrame:
    """Agrega indicadores por bairro, ordenados por pop_acima_800 desc, pop_base desc e nome.

    Preserva todos os bairros com ao menos um setor com moradores, inclusive os menores.
    """
    tabela = agregar_indicadores_proximidade(
        df,
        col_pop=col_pop,
        mascara_validade=None,
        col_grupo=col_bairro,
        col_dist=col_dist,
        col_sem_moradores=col_sem_moradores,
    )
    return tabela.sort_values(
        by=["pop_acima_800", "pop_base", col_bairro],
        ascending=[False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)


def _verificar_linhas_tabela(tabela: pd.DataFrame, nome_tabela: str) -> None:
    for col in COLUNAS_METRICAS:
        if col not in tabela.columns:
            raise AssertionError(f"Coluna '{col}' ausente em {nome_tabela}.")
    for _, linha in tabela.iterrows():
        pop_base = float(linha["pop_base"])
        pop_400 = float(linha["pop_acima_400"])
        pop_800 = float(linha["pop_acima_800"])
        if float(linha["n_setores"]) < 0 or pop_base < 0 or pop_400 < 0 or pop_800 < 0:
            raise AssertionError(f"Contagem negativa encontrada em {nome_tabela}.")
        if pop_400 > pop_base or pop_800 > pop_base or pop_800 > pop_400:
            raise AssertionError(f"Numerador maior que o denominador em {nome_tabela}.")
        for col_num, col_pct in (
            ("pop_acima_400", "pct_acima_400"),
            ("pop_acima_800", "pct_acima_800"),
        ):
            pct = linha[col_pct]
            if pop_base == 0:
                if not pd.isna(pct):
                    raise AssertionError(
                        f"Percentual deve ser NaN com denominador zero em {nome_tabela}."
                    )
            else:
                esperado = 100.0 * float(linha[col_num]) / pop_base
                if pd.isna(pct) or not np.isclose(float(pct), esperado, rtol=1e-9, atol=1e-9):
                    raise AssertionError(
                        f"Percentual diverge de numerador/denominador em {nome_tabela}."
                    )


def _obter_linha_recorte(tabela_recortes: pd.DataFrame, rotulo: str) -> pd.Series:
    sub = tabela_recortes.loc[tabela_recortes["recorte"] == rotulo]
    if len(sub) != 1:
        raise AssertionError(f"Recorte '{rotulo}' ausente ou duplicado.")
    return sub.iloc[0]


def verificar_indicadores(
    df: pd.DataFrame,
    tabela_recortes: pd.DataFrame,
    tabela_bairros: pd.DataFrame,
    col_pop_total: str = "pop_total",
    col_pop_0_14: str = "pop_0_14",
    col_sigilo_0_14: str = "sigilo_0_14",
    col_pop_60_mais: str = "pop_60_mais",
    col_sigilo_60_mais: str = "sigilo_60_mais",
    col_sem_moradores: str = "sem_moradores",
) -> None:
    """Verifica silenciosamente somas, percentuais, limites e exclusão de sigilo e sem moradores.

    Levanta AssertionError com mensagem curta em caso de inconsistência.
    """
    _validar_colunas(
        df,
        [
            col_pop_total,
            col_pop_0_14,
            col_sigilo_0_14,
            col_pop_60_mais,
            col_sigilo_60_mais,
            col_sem_moradores,
            "dist_min_m",
        ],
    )
    if "recorte" not in tabela_recortes.columns:
        raise AssertionError("Coluna 'recorte' ausente na tabela de recortes.")

    _verificar_linhas_tabela(tabela_recortes, "tabela_recortes")
    _verificar_linhas_tabela(tabela_bairros, "tabela_bairros")

    linha_total = _obter_linha_recorte(tabela_recortes, ROTULO_TOTAL)
    linha_fcu = _obter_linha_recorte(tabela_recortes, ROTULO_FCU)
    linha_demais = _obter_linha_recorte(tabela_recortes, ROTULO_DEMAIS)
    linha_0_14 = _obter_linha_recorte(tabela_recortes, ROTULO_0_14)
    linha_60_mais = _obter_linha_recorte(tabela_recortes, ROTULO_60_MAIS)

    for col in ("n_setores", "pop_base", "pop_acima_400", "pop_acima_800"):
        soma_fcu_demais = float(linha_fcu[col]) + float(linha_demais[col])
        if not np.isclose(soma_fcu_demais, float(linha_total[col]), rtol=0.0, atol=1e-9):
            raise AssertionError(f"FCU + demais diverge do total em '{col}'.")
        soma_bairros = float(tabela_bairros[col].sum())
        if not np.isclose(soma_bairros, float(linha_total[col]), rtol=0.0, atol=1e-9):
            raise AssertionError(f"Soma dos bairros diverge do total em '{col}'.")

    limiar_400, limiar_800 = config.LIMIARES_DISTANCIA_M
    mask_400 = df["dist_min_m"] > limiar_400
    mask_800 = df["dist_min_m"] > limiar_800

    mask_moradores = ~df[col_sem_moradores].astype(bool)
    bases_esperadas = (
        (ROTULO_TOTAL, linha_total, mask_moradores, col_pop_total),
        (
            ROTULO_0_14,
            linha_0_14,
            mask_moradores & (~df[col_sigilo_0_14].astype(bool)),
            col_pop_0_14,
        ),
        (
            ROTULO_60_MAIS,
            linha_60_mais,
            mask_moradores & (~df[col_sigilo_60_mais].astype(bool)),
            col_pop_60_mais,
        ),
    )
    for rotulo, linha, mask_valida, col_pop in bases_esperadas:
        if df.loc[mask_valida, col_pop].isna().any():
            raise AssertionError(f"Base de '{rotulo}' contém valores nulos.")
        if df.loc[mask_valida, "dist_min_m"].isna().any():
            raise AssertionError(f"Distância nula na base de '{rotulo}'.")
        if int(linha["n_setores"]) != int(mask_valida.sum()):
            raise AssertionError(f"Número de setores inválido na base de '{rotulo}'.")
        pop_esp = float(df.loc[mask_valida, col_pop].sum())
        if not np.isclose(float(linha["pop_base"]), pop_esp, rtol=0.0, atol=1e-9):
            raise AssertionError(f"População base inválida para '{rotulo}'.")
        pop_400_esp = float(df.loc[mask_valida & mask_400, col_pop].sum())
        if not np.isclose(float(linha["pop_acima_400"]), pop_400_esp, rtol=0.0, atol=1e-9):
            raise AssertionError(f"População acima de 400 m inválida para '{rotulo}'.")
        pop_800_esp = float(df.loc[mask_valida & mask_800, col_pop].sum())
        if not np.isclose(float(linha["pop_acima_800"]), pop_800_esp, rtol=0.0, atol=1e-9):
            raise AssertionError(f"População acima de 800 m inválida para '{rotulo}'.")
