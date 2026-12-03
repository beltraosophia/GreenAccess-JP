"""Cenários de proximidade segundo o score de estrutura dos espaços e verificação."""

from __future__ import annotations

from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from greenaccess_jp import config, equipamentos, indicadores, proximidade

COLUNAS_INDICADORES_CENARIOS: tuple[str, ...] = (
    "cenario",
    "rotulo_cenario",
    "score_minimo",
    *indicadores.COLUNAS_METRICAS,
)

COLUNAS_MUDANCA_FAIXA_CENARIOS: tuple[str, ...] = (
    "cenario",
    "rotulo_cenario",
    "n_setores_base",
    "n_setores_mudaram",
    "pct_setores_mudaram",
    "pop_base",
    "pop_mudou",
    "pct_pop_mudou",
)


def _construir_pontos_setores(
    setores: pd.DataFrame,
    crs: Any,
    col_id_setor: str,
) -> gpd.GeoDataFrame:
    if setores[col_id_setor].isna().any() or setores[col_id_setor].duplicated().any():
        raise ValueError(f"Identificadores nulos ou duplicados em '{col_id_setor}'.")
    if setores["x_ponto"].isna().any() or setores["y_ponto"].isna().any():
        raise ValueError("Colunas 'x_ponto' e 'y_ponto' não podem conter valores nulos.")

    x_arr = setores["x_ponto"].to_numpy(dtype=float)
    y_arr = setores["y_ponto"].to_numpy(dtype=float)
    if not (np.isfinite(x_arr).all() and np.isfinite(y_arr).all()):
        raise ValueError("Colunas 'x_ponto' e 'y_ponto' devem conter valores finitos.")

    return gpd.GeoDataFrame(
        {col_id_setor: setores[col_id_setor].to_numpy()},
        geometry=gpd.points_from_xy(x_arr, y_arr),
        crs=crs,
    )


def calcular_cenarios_estrutura(
    setores: gpd.GeoDataFrame | pd.DataFrame,
    espacos: gpd.GeoDataFrame,
    col_id_setor: str = "CD_SETOR",
    col_id_espaco: str = "id_espaco",
    col_area_espaco: str = "area_m2",
    col_score: str = config.COL_SCORE_ESTRUTURA,
    limiares: tuple[float, float] = config.LIMIARES_DISTANCIA_M,
) -> gpd.GeoDataFrame | pd.DataFrame:
    """Calcula distâncias em metros (EPSG:31985) e faixas nos cenários B e C de estrutura.

    Retorna cópia de ``setores`` acrescida de ``dist_min_m_B``, ``dist_min_m_C``,
    ``faixa_distancia_B`` e ``faixa_distancia_C`` (o cenário A permanece nas colunas
    originais). Levanta KeyError para colunas ausentes e ValueError para cenário vazio ou
    CRS inválido.
    """
    for col in (col_id_setor, "x_ponto", "y_ponto", "dist_min_m", "faixa_distancia"):
        if col not in setores.columns:
            raise KeyError(f"Coluna '{col}' ausente em setores.")
    for col in (col_id_espaco, col_area_espaco, col_score):
        if col not in espacos.columns:
            raise KeyError(f"Coluna '{col}' ausente em espacos.")

    if espacos.crs is None or not espacos.crs.is_projected:
        raise ValueError("A camada de espaços deve possuir CRS métrico projetado.")
    if (
        isinstance(setores, gpd.GeoDataFrame)
        and setores.crs is not None
        and setores.crs != espacos.crs
    ):
        raise ValueError("CRS incompatível entre setores e espaços.")

    if espacos[col_score].isna().any():
        raise ValueError(f"Coluna '{col_score}' contém valores nulos.")
    scores_arr = espacos[col_score].to_numpy(dtype=float)
    n_max = len(config.CATEGORIAS_EQUIPAMENTOS)
    if np.any(scores_arr % 1 != 0) or np.any((scores_arr < 0) | (scores_arr > n_max)):
        raise ValueError(f"Coluna '{col_score}' deve conter inteiros entre 0 e {n_max}.")

    subconjuntos: dict[str, gpd.GeoDataFrame] = {}
    for cenario, corte in config.CENARIOS_ESTRUTURA_CORTES.items():
        sub = espacos.loc[espacos[col_score] >= corte]
        if sub.empty:
            raise ValueError(f"Cenário {cenario} (score >= {corte}) não possui espaços.")
        subconjuntos[cenario] = sub

    pontos = _construir_pontos_setores(setores, espacos.crs, col_id_setor)
    saida = setores.copy()

    mapa_colunas = (
        ("B", config.COL_DIST_CENARIO_B, config.COL_FAIXA_CENARIO_B),
        ("C", config.COL_DIST_CENARIO_C, config.COL_FAIXA_CENARIO_C),
    )
    for cenario, col_dist_out, col_faixa_out in mapa_colunas:
        res = proximidade.distancia_ao_espaco_mais_proximo(
            pontos=pontos,
            espacos=subconjuntos[cenario],
            col_id_ponto=col_id_setor,
            col_id_espaco=col_id_espaco,
            col_area_espaco=col_area_espaco,
        )
        dist_vals = res["dist_min_m"].to_numpy(dtype=float)
        saida[col_dist_out] = dist_vals
        saida[col_faixa_out] = proximidade.classificar_faixa(dist_vals, limiares=limiares)

    return saida


def tabela_indicadores_cenarios(
    df: pd.DataFrame,
    col_pop: str = "pop_total",
    col_sem_moradores: str = "sem_moradores",
    col_dist_a: str = "dist_min_m",
    col_dist_b: str = config.COL_DIST_CENARIO_B,
    col_dist_c: str = config.COL_DIST_CENARIO_C,
) -> pd.DataFrame:
    """Agrega população e percentuais acima de 400 m e acima de 800 m nos cenários A, B e C.

    Reutiliza a base de setores com moradores de ``indicadores.py``. Retorna DataFrame com
    numeradores, denominador e percentuais em %. Levanta KeyError para colunas ausentes e
    ValueError para dados inválidos.
    """
    mapa_dist = {"A": col_dist_a, "B": col_dist_b, "C": col_dist_c}
    for col in (col_pop, col_sem_moradores, *mapa_dist.values()):
        if col not in df.columns:
            raise KeyError(f"Coluna '{col}' ausente no DataFrame.")

    linhas: list[dict[str, Any]] = []
    for cenario in ("A", "B", "C"):
        res = indicadores.agregar_indicadores_proximidade(
            df=df,
            col_pop=col_pop,
            col_dist=mapa_dist[cenario],
            col_sem_moradores=col_sem_moradores,
        )
        metrica = {col: res[col].iloc[0] for col in res.columns}
        linhas.append(
            {
                "cenario": cenario,
                "rotulo_cenario": config.CENARIOS_ESTRUTURA_NOMES[cenario],
                "score_minimo": int(config.CENARIOS_ESTRUTURA_CORTES[cenario]),
                **metrica,
            }
        )

    return pd.DataFrame(linhas, columns=list(COLUNAS_INDICADORES_CENARIOS))


def tabela_mudanca_faixa_cenarios(
    df: pd.DataFrame,
    col_pop: str = "pop_total",
    col_sem_moradores: str = "sem_moradores",
    col_faixa_a: str = "faixa_distancia",
    col_faixa_b: str = config.COL_FAIXA_CENARIO_B,
    col_faixa_c: str = config.COL_FAIXA_CENARIO_C,
) -> pd.DataFrame:
    """Calcula setores e pessoas que mudam de faixa em relação ao cenário A nos cenários B e C.

    Considera a base de setores com moradores (``~sem_moradores``) e reutiliza
    ``proximidade.comparar_faixas``. Retorna DataFrame com totais e percentuais em %.
    Levanta KeyError para colunas ausentes e ValueError para nulos ou valores inválidos.
    """
    for col in (col_pop, col_sem_moradores, col_faixa_a, col_faixa_b, col_faixa_c):
        if col not in df.columns:
            raise KeyError(f"Coluna '{col}' ausente no DataFrame.")

    if df[col_sem_moradores].isna().any():
        raise ValueError(f"Coluna '{col_sem_moradores}' não pode conter valores nulos.")

    df_base = df.loc[~df[col_sem_moradores].astype(bool)]
    if not df_base.empty:
        if df_base[col_pop].isna().any() or (df_base[col_pop] < 0).any():
            raise ValueError(f"Coluna '{col_pop}' contém valores nulos ou negativos na base.")
        for col_f in (col_faixa_a, col_faixa_b, col_faixa_c):
            if df_base[col_f].isna().any():
                raise ValueError(f"Coluna '{col_f}' contém valores nulos na base.")

    linhas: list[dict[str, Any]] = []
    mapa_faixas = (("B", col_faixa_b), ("C", col_faixa_c))

    if df_base.empty:
        for cenario, _ in mapa_faixas:
            linhas.append(
                {
                    "cenario": cenario,
                    "rotulo_cenario": config.CENARIOS_ESTRUTURA_NOMES[cenario],
                    "n_setores_base": 0,
                    "n_setores_mudaram": 0,
                    "pct_setores_mudaram": float("nan"),
                    "pop_base": 0,
                    "pop_mudou": 0,
                    "pct_pop_mudou": float("nan"),
                }
            )
        return pd.DataFrame(linhas, columns=list(COLUNAS_MUDANCA_FAIXA_CENARIOS))

    n_base = int(len(df_base))
    pop_arr = df_base[col_pop].to_numpy(dtype=float)
    eh_inteira = bool(
        np.issubdtype(df_base[col_pop].dtype, np.integer) or np.all(pop_arr % 1 == 0)
    )

    for cenario, col_f in mapa_faixas:
        if eh_inteira:
            pop_int = pop_arr.astype(np.int64)
            comp = proximidade.comparar_faixas(df_base[col_faixa_a], df_base[col_f], pop_int)
            n_mud = int(comp.n_setores_mudaram)
            pop_base: int | float = int(pop_int.sum())
            pop_mud: int | float = int(comp.populacao_mudou)
        else:
            zeros = np.zeros(n_base, dtype=np.int64)
            comp = proximidade.comparar_faixas(df_base[col_faixa_a], df_base[col_f], zeros)
            n_mud = int(comp.n_setores_mudaram)
            mudou = (
                df_base[col_faixa_a].astype(str).to_numpy()
                != df_base[col_f].astype(str).to_numpy()
            )
            pop_base = float(pop_arr.sum())
            pop_mud = float(pop_arr[mudou].sum())

        pct_set = 100.0 * n_mud / n_base
        pct_pop = 100.0 * float(pop_mud) / float(pop_base) if pop_base > 0 else float("nan")
        linhas.append(
            {
                "cenario": cenario,
                "rotulo_cenario": config.CENARIOS_ESTRUTURA_NOMES[cenario],
                "n_setores_base": n_base,
                "n_setores_mudaram": n_mud,
                "pct_setores_mudaram": pct_set,
                "pop_base": pop_base,
                "pop_mudou": pop_mud,
                "pct_pop_mudou": pct_pop,
            }
        )

    return pd.DataFrame(linhas, columns=list(COLUNAS_MUDANCA_FAIXA_CENARIOS))


def _comparar_tabelas_verificacao(
    obtida: pd.DataFrame,
    referencia: pd.DataFrame,
    nome_tabela: str,
) -> None:
    if list(obtida.columns) != list(referencia.columns) or len(obtida) != len(referencia):
        raise AssertionError(f"Estrutura inválida em {nome_tabela}.")
    for col in referencia.columns:
        s_obt = obtida[col].reset_index(drop=True)
        s_ref = referencia[col].reset_index(drop=True)
        if pd.api.types.is_numeric_dtype(s_ref.dtype):
            a = s_obt.to_numpy(dtype=float)
            b = s_ref.to_numpy(dtype=float)
            if not np.allclose(a, b, rtol=0.0, atol=1e-9, equal_nan=True):
                raise AssertionError(f"Valores divergentes na coluna '{col}' de {nome_tabela}.")
        elif (s_obt.astype(str) != s_ref.astype(str)).any():
            raise AssertionError(f"Rótulos divergentes na coluna '{col}' de {nome_tabela}.")


def verificar_cenarios_estrutura(
    df_cenarios: pd.DataFrame,
    espacos: gpd.GeoDataFrame,
    tabela_funil: pd.DataFrame | None = None,
    tabela_cenarios: pd.DataFrame | None = None,
    tabela_mudanca: pd.DataFrame | None = None,
    col_id_setor: str = "CD_SETOR",
    col_id_espaco: str = "id_espaco",
    col_area_espaco: str = "area_m2",
    col_score: str = config.COL_SCORE_ESTRUTURA,
    col_pop: str = "pop_total",
    col_sem_moradores: str = "sem_moradores",
    col_dist_a: str = "dist_min_m",
    col_faixa_a: str = "faixa_distancia",
    limiares: tuple[float, float] = config.LIMIARES_DISTANCIA_M,
) -> None:
    """Verifica silenciosamente cenário A, aninhamento, monotonicidade, score, funil e somas.

    Levanta KeyError para colunas ausentes nas camadas de entrada e AssertionError em caso
    de inconsistência.
    """
    colunas_df = (
        col_id_setor,
        "x_ponto",
        "y_ponto",
        col_pop,
        col_sem_moradores,
        col_dist_a,
        col_faixa_a,
        config.COL_DIST_CENARIO_B,
        config.COL_DIST_CENARIO_C,
        config.COL_FAIXA_CENARIO_B,
        config.COL_FAIXA_CENARIO_C,
    )
    for col in colunas_df:
        if col not in df_cenarios.columns:
            raise KeyError(f"Coluna '{col}' ausente em df_cenarios.")
    for col in (col_id_espaco, col_area_espaco, col_score):
        if col not in espacos.columns:
            raise KeyError(f"Coluna '{col}' ausente em espacos.")

    if espacos[col_score].isna().any():
        raise AssertionError("Coluna de score contém valores nulos.")
    scores = espacos[col_score].to_numpy(dtype=float)
    n_max = len(config.CATEGORIAS_EQUIPAMENTOS)
    if np.any(scores % 1 != 0) or np.any((scores < 0) | (scores > n_max)):
        raise AssertionError("Score fora do intervalo permitido de 0 a 4.")

    if tabela_funil is not None:
        equipamentos.verificar_equipamentos(espacos, tabela_funil, col_score=col_score)

    if espacos[col_id_espaco].isna().any() or espacos[col_id_espaco].duplicated().any():
        raise AssertionError(f"Identificadores inválidos em '{col_id_espaco}'.")

    esp_a = espacos.loc[espacos[col_score] >= config.CENARIOS_ESTRUTURA_CORTES["A"]]
    esp_b = espacos.loc[espacos[col_score] >= config.CENARIOS_ESTRUTURA_CORTES["B"]]
    esp_c = espacos.loc[espacos[col_score] >= config.CENARIOS_ESTRUTURA_CORTES["C"]]
    if esp_a.empty or esp_b.empty or esp_c.empty:
        raise AssertionError("Todos os cenários devem possuir ao menos um espaço.")

    ids_todos = set(espacos[col_id_espaco])
    ids_a = set(esp_a[col_id_espaco])
    ids_b = set(esp_b[col_id_espaco])
    ids_c = set(esp_c[col_id_espaco])
    if ids_a != ids_todos or not ids_c.issubset(ids_b) or not ids_b.issubset(ids_a):
        raise AssertionError("Espaços não formam subconjuntos aninhados C <= B <= A.")

    if espacos.crs is None or not espacos.crs.is_projected:
        raise AssertionError("CRS dos espaços ausente ou não projetado.")
    try:
        pontos = _construir_pontos_setores(df_cenarios, espacos.crs, col_id_setor)
        res_a = proximidade.distancia_ao_espaco_mais_proximo(
            pontos=pontos,
            espacos=esp_a,
            col_id_ponto=col_id_setor,
            col_id_espaco=col_id_espaco,
            col_area_espaco=col_area_espaco,
        )
        faixa_a_rec = proximidade.classificar_faixa(res_a["dist_min_m"], limiares=limiares)
    except ValueError as exc:
        raise AssertionError(str(exc)) from exc

    dist_a = df_cenarios[col_dist_a].to_numpy(dtype=float)
    dist_a_rec = res_a["dist_min_m"].to_numpy(dtype=float)
    if not np.isfinite(dist_a).all() or (dist_a < 0.0).any():
        raise AssertionError("Distâncias inválidas no cenário A.")
    if not np.array_equal(dist_a_rec, dist_a):
        raise AssertionError("Cenário A não reproduz dist_min_m com diferença zero.")

    if df_cenarios[col_faixa_a].isna().any():
        raise AssertionError("Faixas nulas no cenário A.")
    faixa_a_str = df_cenarios[col_faixa_a].astype(str).to_numpy()
    if (pd.Series(faixa_a_rec).astype(str).to_numpy() != faixa_a_str).any():
        raise AssertionError("Cenário A não reproduz faixa_distancia da camada original.")

    dist_b = df_cenarios[config.COL_DIST_CENARIO_B].to_numpy(dtype=float)
    dist_c = df_cenarios[config.COL_DIST_CENARIO_C].to_numpy(dtype=float)
    if not (np.isfinite(dist_b).all() and np.isfinite(dist_c).all()):
        raise AssertionError("Distâncias não finitas nos cenários B ou C.")
    if (dist_b < dist_a).any():
        raise AssertionError("Distância no cenário B inferior à do cenário A.")
    if (dist_c < dist_b).any():
        raise AssertionError("Distância no cenário C inferior à do cenário B.")

    for col_f, dist_vals, rot in (
        (config.COL_FAIXA_CENARIO_B, dist_b, "B"),
        (config.COL_FAIXA_CENARIO_C, dist_c, "C"),
    ):
        if df_cenarios[col_f].isna().any():
            raise AssertionError(f"Faixas nulas no cenário {rot}.")
        faixa_rec = proximidade.classificar_faixa(dist_vals, limiares=limiares)
        faixa_rec_arr = pd.Series(faixa_rec).astype(str).to_numpy()
        if (faixa_rec_arr != df_cenarios[col_f].astype(str).to_numpy()).any():
            raise AssertionError(f"Faixas inconsistentes com distâncias no cenário {rot}.")

    if df_cenarios[col_sem_moradores].isna().any():
        raise AssertionError(f"Coluna '{col_sem_moradores}' contém valores nulos.")
    df_base = df_cenarios.loc[~df_cenarios[col_sem_moradores].astype(bool)]
    if df_base[col_pop].isna().any() or (df_base[col_pop] < 0).any():
        raise AssertionError(f"Coluna '{col_pop}' inválida na base de moradores.")

    pop_arr = df_base[col_pop].to_numpy(dtype=float)
    eh_inteira = bool(
        np.issubdtype(df_base[col_pop].dtype, np.integer) or np.all(pop_arr % 1 == 0)
    )
    pop_base_num = int(pop_arr.astype(np.int64).sum()) if eh_inteira else float(pop_arr.sum())
    cats_faixa = set(proximidade.CATEGORIAS_FAIXAS_DISTANCIA)

    for rot, col_f in (
        ("A", col_faixa_a),
        ("B", config.COL_FAIXA_CENARIO_B),
        ("C", config.COL_FAIXA_CENARIO_C),
    ):
        serie_f = df_base[col_f].astype(str)
        if not set(serie_f).issubset(cats_faixa):
            raise AssertionError(f"Categorias desconhecidas de faixa no cenário {rot}.")
        if eh_inteira:
            soma_faixas = sum(
                int(df_base.loc[serie_f == f, col_pop].astype(np.int64).sum())
                for f in proximidade.CATEGORIAS_FAIXAS_DISTANCIA
            )
            if soma_faixas != pop_base_num:
                raise AssertionError(f"Soma das três faixas diverge da base no cenário {rot}.")
        else:
            soma_faixas_f = sum(
                float(df_base.loc[serie_f == f, col_pop].sum())
                for f in proximidade.CATEGORIAS_FAIXAS_DISTANCIA
            )
            if not np.isclose(soma_faixas_f, float(pop_base_num), rtol=0.0, atol=1e-9):
                raise AssertionError(f"Soma das três faixas diverge da base no cenário {rot}.")

    if tabela_cenarios is not None:
        ref_cen = tabela_indicadores_cenarios(
            df_cenarios,
            col_pop=col_pop,
            col_sem_moradores=col_sem_moradores,
            col_dist_a=col_dist_a,
        )
        _comparar_tabelas_verificacao(tabela_cenarios, ref_cen, "tabela_cenarios")

    if tabela_mudanca is not None:
        ref_mud = tabela_mudanca_faixa_cenarios(
            df_cenarios,
            col_pop=col_pop,
            col_sem_moradores=col_sem_moradores,
            col_faixa_a=col_faixa_a,
        )
        _comparar_tabelas_verificacao(tabela_mudanca, ref_mud, "tabela_mudanca")


COLUNAS_SENSIBILIDADE_ESTRUTURA: tuple[str, ...] = (
    "variante",
    "cenario",
    "n_espacos",
    *indicadores.COLUNAS_METRICAS,
)


def tabela_sensibilidade_estrutura(
    setores: gpd.GeoDataFrame | pd.DataFrame,
    espacos_por_variante: dict[str, gpd.GeoDataFrame],
    tabela_cenarios: pd.DataFrame | None = None,
    variante_padrao: str | None = None,
    col_id_setor: str = "CD_SETOR",
    col_id_espaco: str = "id_espaco",
    col_area_espaco: str = "area_m2",
    col_score: str = config.COL_SCORE_ESTRUTURA,
    col_pop: str = "pop_total",
    col_sem_moradores: str = "sem_moradores",
    limiares: tuple[float, float] = config.LIMIARES_DISTANCIA_M,
) -> pd.DataFrame:
    """Calcula a sensibilidade dos cenários B e C a variantes do score de estrutura.

    Retorna DataFrame com contagens inteiras (espaços, setores e população) e percentuais
    em % (float) acima de 400 m e 800 m. Levanta KeyError para colunas ou variante padrão
    ausentes, ValueError para entradas inválidas ou cenário vazio, e AssertionError se a
    variante padrão divergir da tabela de cenários.
    """
    if not espacos_por_variante:
        raise ValueError("espacos_por_variante não pode ser vazio.")

    nome_padrao = (
        next(iter(espacos_por_variante)) if variante_padrao is None else variante_padrao
    )
    if nome_padrao not in espacos_por_variante:
        raise KeyError(f"Variante padrão '{nome_padrao}' ausente em espacos_por_variante.")

    linhas: list[dict[str, Any]] = []
    for variante, espacos_var in espacos_por_variante.items():
        setores_var = calcular_cenarios_estrutura(
            setores=setores,
            espacos=espacos_var,
            col_id_setor=col_id_setor,
            col_id_espaco=col_id_espaco,
            col_area_espaco=col_area_espaco,
            col_score=col_score,
            limiares=limiares,
        )
        tab_var = tabela_indicadores_cenarios(
            setores_var,
            col_pop=col_pop,
            col_sem_moradores=col_sem_moradores,
        )
        for cenario in ("B", "C"):
            corte = config.CENARIOS_ESTRUTURA_CORTES[cenario]
            n_espacos = int((espacos_var[col_score] >= corte).sum())
            sub = tab_var.loc[tab_var["cenario"] == cenario]
            metrica = {col: sub[col].iloc[0] for col in indicadores.COLUNAS_METRICAS}
            linhas.append(
                {
                    "variante": str(variante),
                    "cenario": cenario,
                    "n_espacos": n_espacos,
                    **metrica,
                }
            )

    saida = pd.DataFrame(linhas, columns=list(COLUNAS_SENSIBILIDADE_ESTRUTURA))

    espacos_padrao = espacos_por_variante[nome_padrao]
    if tabela_cenarios is None:
        setores_ref = calcular_cenarios_estrutura(
            setores=setores,
            espacos=espacos_padrao,
            col_id_setor=col_id_setor,
            col_id_espaco=col_id_espaco,
            col_area_espaco=col_area_espaco,
            col_score=col_score,
            limiares=limiares,
        )
        ref_cenarios = tabela_indicadores_cenarios(
            setores_ref,
            col_pop=col_pop,
            col_sem_moradores=col_sem_moradores,
        )
    else:
        ref_cenarios = tabela_cenarios

    for col in ("cenario", *indicadores.COLUNAS_METRICAS):
        if col not in ref_cenarios.columns:
            raise AssertionError(f"Coluna '{col}' ausente na tabela de cenários.")

    ref_bc = ref_cenarios.loc[ref_cenarios["cenario"].isin(("B", "C"))].reset_index(drop=True)
    obt_padrao = saida.loc[saida["variante"] == str(nome_padrao)].reset_index(drop=True)
    if list(obt_padrao["cenario"]) != ["B", "C"] or list(ref_bc["cenario"]) != ["B", "C"]:
        raise AssertionError("Linhas B e C inválidas na comparação da variante padrão.")

    for idx, cenario in enumerate(("B", "C")):
        corte = config.CENARIOS_ESTRUTURA_CORTES[cenario]
        n_esp_ref = int((espacos_padrao[col_score] >= corte).sum())
        if int(obt_padrao["n_espacos"].iloc[idx]) != n_esp_ref:
            raise AssertionError(
                f"Número de espaços divergente na variante padrão no cenário {cenario}."
            )

    for col in indicadores.COLUNAS_METRICAS:
        s_obt = obt_padrao[col]
        s_ref = ref_bc[col]
        if pd.api.types.is_integer_dtype(s_obt) and pd.api.types.is_integer_dtype(s_ref):
            if np.any(s_obt.to_numpy(dtype=np.int64) != s_ref.to_numpy(dtype=np.int64)):
                raise AssertionError(
                    f"Diferença não nula na coluna '{col}' da variante padrão."
                )
        else:
            a = s_obt.to_numpy(dtype=np.float64)
            b = s_ref.to_numpy(dtype=np.float64)
            if np.any(np.isnan(a) != np.isnan(b)):
                raise AssertionError(
                    f"Valores ausentes divergentes na coluna '{col}' da variante padrão."
                )
            mask_val = ~np.isnan(a)
            if np.any(a[mask_val] - b[mask_val] != 0.0):
                raise AssertionError(
                    f"Diferença não nula na coluna '{col}' da variante padrão."
                )

    return saida
