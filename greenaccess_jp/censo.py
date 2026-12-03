"""Leitura, inspeção e limpeza dos dados do Censo 2022 (IBGE): malha, demografia, renda e sigilo."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from greenaccess_jp import config

MARCADORES_AUSENTE_TEXTO = {"", ".", "-", "None", "nan", "NaN", "<NA>"}


def limpar_texto_opcional(serie: pd.Series, valor_padrao: str | None = None) -> pd.Series:
    """Converte marcadores de vazio ('.', '-', NaN) em valor_padrao (None ou rótulo)."""
    s_str = serie.astype(str).str.strip()
    invalido = serie.isna() | s_str.isin(MARCADORES_AUSENTE_TEXTO)
    resultado = s_str.where(~invalido, other=valor_padrao)
    return resultado


def carregar_malha_pb(caminho_gpkg: Path | str) -> gpd.GeoDataFrame:
    """Lê o GeoPackage da malha de setores da Paraíba garantindo CD_SETOR como texto."""
    caminho_abs = config.resolver_caminho(caminho_gpkg)
    gdf = gpd.read_file(caminho_abs)
    gdf["CD_SETOR"] = gdf["CD_SETOR"].astype(str).str.strip()
    gdf["CD_MUN"] = gdf["CD_MUN"].astype(str).str.strip()
    return gdf


def carregar_csv_zip_ibge(
    caminho_zip: Path | str,
    prefixo_mun: str | None = config.CD_MUN_JP,
) -> tuple[pd.DataFrame, str]:
    """Lê o arquivo CSV dentro de um ZIP do IBGE como texto (dtype=str) e filtra o município.

    Retorna o DataFrame filtrado (coluna padronizada 'CD_SETOR') e o nome original de geocódigo.
    """
    caminho_abs = config.resolver_caminho(caminho_zip)
    caminho_rel = config.caminho_relativo(caminho_abs)
    with zipfile.ZipFile(caminho_abs) as zf:
        nomes_csv = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not nomes_csv:
            raise FileNotFoundError(f"Nenhum arquivo CSV encontrado em {caminho_rel}")
        nome_csv = nomes_csv[0]
        with zf.open(nome_csv) as f_head:
            primeira_linha = f_head.readline().decode("utf-8", errors="replace")
            separador = ";" if ";" in primeira_linha else ","
        with zf.open(nome_csv) as f_csv:
            df = pd.read_csv(f_csv, sep=separador, dtype=str, low_memory=False)

    colunas_setor = [c for c in df.columns if c.upper() == "CD_SETOR"]
    if not colunas_setor:
        raise KeyError(f"Coluna CD_SETOR não encontrada em {caminho_rel}: {list(df.columns[:10])}")
    col_original = colunas_setor[0]
    if col_original != "CD_SETOR":
        df = df.rename(columns={col_original: "CD_SETOR"})

    df["CD_SETOR"] = df["CD_SETOR"].astype(str).str.strip()
    if prefixo_mun is not None:
        df = df[df["CD_SETOR"].str.startswith(prefixo_mun)].copy()
    return df.reset_index(drop=True), col_original


def diagnosticar_chaves_cd_setor(
    gdf_malha_jp: gpd.GeoDataFrame,
    df_demo_jp: pd.DataFrame,
    df_renda_jp: pd.DataFrame,
    col_orig_demo: str = "CD_setor",
    col_orig_renda: str = "CD_SETOR",
) -> pd.DataFrame:
    """Inspeciona formato, comprimento, caracteres não numéricos e interseção de CD_SETOR."""
    s_malha_total = gdf_malha_jp["CD_SETOR"].astype(str).str.strip()
    s_malha_urb = gdf_malha_jp.loc[
        gdf_malha_jp["SITUACAO"] == "Urbana", "CD_SETOR"
    ].astype(str).str.strip()
    s_demo = df_demo_jp["CD_SETOR"].astype(str).str.strip()
    s_renda = df_renda_jp["CD_SETOR"].astype(str).str.strip()

    set_malha_total = set(s_malha_total)
    set_malha_urb = set(s_malha_urb)

    fontes = [
        ("Malha GPKG (total município)", "CD_SETOR", s_malha_total),
        ("Malha GPKG (apenas Urbana)", "CD_SETOR", s_malha_urb),
        ("CSV Demografia (filtrado 2507507)", col_orig_demo, s_demo),
        ("CSV Renda Responsável (filtrado 2507507)", col_orig_renda, s_renda),
    ]

    linhas = []
    for nome_fonte, col_nome, serie in fontes:
        comprimentos = serie.str.len().value_counts().to_dict()
        n_nao_digito = int((~serie.str.isdigit()).sum())
        conj = set(serie)
        linhas.append(
            {
                "fonte": nome_fonte,
                "coluna_original": col_nome,
                "n_registros": len(serie),
                "n_chaves_unicas": len(conj),
                "distribuicao_comprimento": str(comprimentos),
                "n_com_nao_digitos": n_nao_digito,
                "casam_com_malha_total": len(conj & set_malha_total),
                "casam_com_malha_urbana": len(conj & set_malha_urb),
            }
        )
    return pd.DataFrame(linhas)


def diagnosticar_valores_nao_numericos(
    df: pd.DataFrame,
    colunas: list[str],
    nome_fonte: str,
) -> pd.DataFrame:
    """Lista os marcadores não numéricos distintos (ex.: 'X', '.', '-') e suas contagens."""
    registros = []
    for col in colunas:
        s_raw = df[col].astype(str).str.strip()
        s_num = pd.to_numeric(s_raw.str.replace(",", ".", regex=False), errors="coerce")
        mask_nao_num = df[col].isna() | s_num.isna()
        contagem_nao_num = (
            s_raw[mask_nao_num].value_counts(dropna=False).to_dict()
            if mask_nao_num.any()
            else {}
        )
        registros.append(
            {
                "fonte": nome_fonte,
                "variavel": col,
                "n_registros": len(df),
                "n_numericos_validos": int((~mask_nao_num).sum()),
                "n_nao_numericos": int(mask_nao_num.sum()),
                "valores_nao_numericos": str(contagem_nao_num),
            }
        )
    return pd.DataFrame(registros)


def avaliar_sigilo_grupo(
    df: pd.DataFrame,
    colunas: tuple[str, ...] | list[str],
) -> tuple[pd.Series, pd.Series]:
    """Avalia sigilo de um grupo de variáveis e retorna (soma_ou_valor, flag_sigilo).

    Se coluna não numérica ou ausente (NaN), `flag_sigilo` recebe True e valor NaN (sem imputação).
    """
    if not colunas:
        raise ValueError("A lista de colunas não pode ser vazia.")

    matriz_num = pd.DataFrame(index=df.index)
    for col in colunas:
        if col not in df.columns:
            raise KeyError(f"Coluna '{col}' ausente no DataFrame.")
        s_raw = df[col]
        s_str = s_raw.astype(str).str.strip().str.replace(",", ".", regex=False)
        num = pd.to_numeric(s_str, errors="coerce")
        num = num.where(s_raw.notna(), other=np.nan)
        matriz_num[col] = num

    flag_sigilo = matriz_num.isna().any(axis=1)
    if len(colunas) == 1:
        resultado = matriz_num[colunas[0]].copy()
    else:
        resultado = matriz_num.sum(axis=1, min_count=len(colunas))
    resultado = resultado.where(~flag_sigilo, other=np.nan)
    return resultado, flag_sigilo


def realizar_conferencias_cruzadas_malha(
    gdf_malha_jp: gpd.GeoDataFrame,
    df_demo_jp: pd.DataFrame,
) -> dict[str, Any]:
    """Executa as conferências cruzadas sem alterar os dados."""
    df_m = gdf_malha_jp.copy()
    col_sit_det = "CD_SIT" if "CD_SIT" in df_m.columns else "CD_SITUACAO"
    col_pop_malha = "v0001" if "v0001" in df_m.columns else "V0001"
    col_dom_malha = "v0002" if "v0002" in df_m.columns else "V0002"
    col_dpo_malha = "v0007" if "v0007" in df_m.columns else "V0007"

    df_m["cd_sit_str"] = df_m[col_sit_det].astype(str).str.strip()
    df_m["cd_tipo_str"] = df_m["CD_TIPO"].astype(str).str.strip()
    df_m["cd_fcu_limpo"] = limpar_texto_opcional(df_m["CD_FCU"], valor_padrao=None)
    df_m["is_fcu_por_cd_fcu"] = df_m["cd_fcu_limpo"].notna()
    df_m["is_fcu_por_cd_tipo"] = df_m["cd_tipo_str"] == "1"

    urb_por_situacao = df_m["SITUACAO"] == "Urbana"
    urb_por_cd_sit = df_m["cd_sit_str"].isin({"1", "2", "3"})
    divergencia_urbana = int((urb_por_situacao != urb_por_cd_sit).sum())

    # Setores com CD_SIT == 9 (massa d'água)
    setores_massa_dagua = df_m[df_m["cd_sit_str"] == "9"][
        ["CD_SETOR", "SITUACAO", col_sit_det, "CD_TIPO", col_pop_malha, "AREA_KM2"]
    ].copy()

    divergencia_fcu = int((df_m["is_fcu_por_cd_tipo"] != df_m["is_fcu_por_cd_fcu"]).sum())

    tabela_situacao = (
        df_m.groupby(
            ["SITUACAO", col_sit_det, "CD_TIPO", "is_fcu_por_cd_fcu"], dropna=False
        )
        .agg(
            n_setores=("CD_SETOR", "count"),
            populacao_v0001=(col_pop_malha, lambda s: int(pd.to_numeric(s).sum())),
        )
        .reset_index()
    )

    df_urb = df_m[urb_por_situacao].copy()
    cols_base_urb = [
        "CD_SETOR",
        col_pop_malha,
        col_dom_malha,
        col_dpo_malha,
        "CD_TIPO",
        "NM_BAIRRO",
    ]
    merged = df_urb[cols_base_urb].merge(
        df_demo_jp[["CD_SETOR", config.COL_POP_DEMOGRAFIA]],
        on="CD_SETOR",
        how="left",
        indicator=True,
    )
    merged["v0001_num"] = pd.to_numeric(merged[col_pop_malha], errors="coerce")
    merged["v01006_num"] = pd.to_numeric(merged[config.COL_POP_DEMOGRAFIA], errors="coerce")
    merged["diferenca_pop"] = merged["v0001_num"] - merged["v01006_num"]

    ausentes_csv = merged[merged["_merge"] == "left_only"].copy()
    presentes_csv = merged[merged["_merge"] == "both"].copy()
    presentes_sigilo_v01006 = presentes_csv[presentes_csv["v01006_num"].isna()].copy()
    presentes_validos = presentes_csv[presentes_csv["v01006_num"].notna()].copy()
    diferentes = presentes_validos[presentes_validos["diferenca_pop"] != 0].copy()

    resumo_ausentes_csv = (
        ausentes_csv.groupby([col_pop_malha, col_dom_malha, col_dpo_malha, "CD_TIPO"], dropna=False)
        .size()
        .reset_index(name="n_setores")
    )

    return {
        "divergencia_urbana_vs_cd_sit_123": divergencia_urbana,
        "n_setores_massa_dagua_cd_sit_9": len(setores_massa_dagua),
        "setores_massa_dagua_df": setores_massa_dagua,
        "divergencia_fcu_tipo_vs_cd_fcu": divergencia_fcu,
        "tabela_situacao_municipio": tabela_situacao,
        "n_urbanos_total": len(df_urb),
        "n_urbanos_presentes_csv_demo": len(presentes_csv),
        "n_urbanos_ausentes_csv_demo": len(ausentes_csv),
        "n_ausentes_csv_com_pop_zero": int((ausentes_csv["v0001_num"] == 0).sum()),
        "n_presentes_csv_com_pop_zero": int((presentes_csv["v0001_num"] == 0).sum()),
        "n_presentes_csv_com_v01006_sigilo": len(presentes_sigilo_v01006),
        "pop_em_setores_com_v01006_sigilo": int(presentes_sigilo_v01006["v0001_num"].sum()),
        "n_urbanos_com_v01006_numerico": len(presentes_validos),
        "n_setores_v0001_diferente_v01006": len(diferentes),
        "diferenca_max_abs_v0001_v01006": (
            float(presentes_validos["diferenca_pop"].abs().max())
            if len(presentes_validos) > 0
            else 0.0
        ),
        "resumo_ausentes_csv_df": resumo_ausentes_csv,
    }


def construir_camada_setores_urbanos(
    gdf_malha_pb: gpd.GeoDataFrame,
    df_demo_jp: pd.DataFrame,
    df_renda_jp: pd.DataFrame,
    cd_mun: str = config.CD_MUN_JP,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame, pd.DataFrame]:
    """Filtra setores urbanos de João Pessoa, integra demografia/renda, cria flags e reprojeta.

    Retorna: GeoDataFrame em EPSG:31985, funil de filtragem, cobertura e sigilo.
    """
    n_pb = len(gdf_malha_pb)
    col_pop_m = "v0001" if "v0001" in gdf_malha_pb.columns else "V0001"
    col_dom_m = "v0002" if "v0002" in gdf_malha_pb.columns else "V0002"
    col_dpo_m = "v0007" if "v0007" in gdf_malha_pb.columns else "V0007"
    col_sit_det = "CD_SIT" if "CD_SIT" in gdf_malha_pb.columns else "CD_SITUACAO"

    gdf_jp = gdf_malha_pb[gdf_malha_pb["CD_MUN"].astype(str).str.strip() == cd_mun].copy()
    n_jp = len(gdf_jp)
    pop_jp = int(pd.to_numeric(gdf_jp[col_pop_m], errors="coerce").fillna(0).sum())

    gdf_urb = gdf_jp[gdf_jp["SITUACAO"] == "Urbana"].copy().reset_index(drop=True)
    n_urb = len(gdf_urb)
    pop_urb = int(pd.to_numeric(gdf_urb[col_pop_m], errors="coerce").fillna(0).sum())

    gdf_urb["CD_SETOR"] = gdf_urb["CD_SETOR"].astype(str).str.strip()
    gdf_urb["CD_SIT"] = gdf_urb[col_sit_det].astype(str).str.strip()
    gdf_urb["CD_TIPO"] = gdf_urb["CD_TIPO"].astype(str).str.strip()

    gdf_urb["CD_BAIRRO"] = limpar_texto_opcional(gdf_urb["CD_BAIRRO"], valor_padrao=None)
    gdf_urb["NM_BAIRRO"] = limpar_texto_opcional(
        gdf_urb["NM_BAIRRO"], valor_padrao=config.BAIRRO_NULO_ROTULO
    )

    gdf_urb["CD_FCU"] = limpar_texto_opcional(gdf_urb["CD_FCU"], valor_padrao=None)
    gdf_urb["NM_FCU"] = limpar_texto_opcional(gdf_urb["NM_FCU"], valor_padrao=None)
    gdf_urb["is_fcu"] = gdf_urb["CD_FCU"].notna()

    gdf_urb["pop_total"] = pd.to_numeric(gdf_urb[col_pop_m], errors="raise").astype("int64")
    gdf_urb["sem_moradores"] = gdf_urb["pop_total"] == 0
    gdf_urb["domicilios_total"] = pd.to_numeric(gdf_urb[col_dom_m], errors="raise").astype("int64")
    gdf_urb["domicilios_ocupados"] = pd.to_numeric(gdf_urb[col_dpo_m], errors="raise").astype(
        "int64"
    )

    cols_demo = [
        "CD_SETOR",
        config.COL_POP_DEMOGRAFIA,
        *config.COLS_IDADE_0_14,
        *config.COLS_IDADE_60_MAIS,
    ]
    df_d = df_demo_jp[cols_demo].copy()
    df_d["presente_csv_demografia"] = True

    gdf_urb = gdf_urb.merge(df_d, on="CD_SETOR", how="left")
    gdf_urb["presente_csv_demografia"] = (
        gdf_urb["presente_csv_demografia"].notna() & gdf_urb["presente_csv_demografia"].astype(bool)
    )

    com_moradores = ~gdf_urb["sem_moradores"]

    pop_demo_num, sigilo_v01006 = avaliar_sigilo_grupo(gdf_urb, (config.COL_POP_DEMOGRAFIA,))
    gdf_urb["pop_demografia_csv"] = pop_demo_num
    gdf_urb["sigilo_pop_demografia"] = sigilo_v01006 & com_moradores

    pop_0_14, sigilo_0_14 = avaliar_sigilo_grupo(gdf_urb, config.COLS_IDADE_0_14)
    gdf_urb["pop_0_14"] = pop_0_14
    gdf_urb["sigilo_0_14"] = sigilo_0_14 & com_moradores

    pop_60_mais, sigilo_60_mais = avaliar_sigilo_grupo(gdf_urb, config.COLS_IDADE_60_MAIS)
    gdf_urb["pop_60_mais"] = pop_60_mais
    gdf_urb["sigilo_60_mais"] = sigilo_60_mais & com_moradores

    cols_renda = [
        "CD_SETOR",
        config.COL_RESP_DPPO,
        config.COL_MORADORES_DPPO,
        config.COL_RENDA_MEDIA_RESP,
    ]
    df_r = df_renda_jp[cols_renda].copy()
    df_r["presente_csv_renda"] = True

    gdf_urb = gdf_urb.merge(df_r, on="CD_SETOR", how="left")
    gdf_urb["presente_csv_renda"] = (
        gdf_urb["presente_csv_renda"].notna() & gdf_urb["presente_csv_renda"].astype(bool)
    )

    resp_dppo, _ = avaliar_sigilo_grupo(gdf_urb, (config.COL_RESP_DPPO,))
    moradores_dppo, _ = avaliar_sigilo_grupo(gdf_urb, (config.COL_MORADORES_DPPO,))
    renda_media, sigilo_renda = avaliar_sigilo_grupo(gdf_urb, (config.COL_RENDA_MEDIA_RESP,))

    gdf_urb["n_responsaveis_dppo"] = resp_dppo
    gdf_urb["moradores_dppo"] = moradores_dppo
    gdf_urb["renda_media_resp"] = renda_media
    gdf_urb["sigilo_renda"] = sigilo_renda & com_moradores

    gdf_urb = gdf_urb.to_crs(config.CRS_METRICO)

    colunas_finais = [
        "CD_SETOR",
        "CD_MUN",
        "NM_MUN",
        "SITUACAO",
        "CD_SIT",
        "CD_TIPO",
        "AREA_KM2",
        "CD_BAIRRO",
        "NM_BAIRRO",
        "CD_FCU",
        "NM_FCU",
        "is_fcu",
        "pop_total",
        "sem_moradores",
        "domicilios_total",
        "domicilios_ocupados",
        "presente_csv_demografia",
        "pop_demografia_csv",
        "sigilo_pop_demografia",
        "pop_0_14",
        "sigilo_0_14",
        "pop_60_mais",
        "sigilo_60_mais",
        "presente_csv_renda",
        "n_responsaveis_dppo",
        "moradores_dppo",
        "renda_media_resp",
        "sigilo_renda",
        "geometry",
    ]
    gdf_final = gpd.GeoDataFrame(
        gdf_urb[colunas_finais], geometry="geometry", crs=config.CRS_METRICO
    )

    df_funil = pd.DataFrame(
        [
            {
                "etapa": "1. Malha estadual (PB_setores_CD2022.gpkg)",
                "n_setores": n_pb,
                "pop_total": int(
                    pd.to_numeric(gdf_malha_pb[col_pop_m], errors="coerce").fillna(0).sum()
                ),
                "motivo_filtro": "Total de setores censitários da Paraíba",
            },
            {
                "etapa": "2. Município de João Pessoa (CD_MUN == '2507507')",
                "n_setores": n_jp,
                "pop_total": pop_jp,
                "motivo_filtro": f"Excluídos {n_pb - n_jp} setores de outros municípios da PB",
            },
            {
                "etapa": "3. Setores urbanos (SITUACAO == 'Urbana')",
                "n_setores": n_urb,
                "pop_total": pop_urb,
                "motivo_filtro": (
                    f"Excluídos {n_jp - n_urb} setores não urbanos "
                    "(3 rurais CD_SIT=8 e 1 massa d'água CD_SIT=9)"
                ),
            },
            {
                "etapa": "3a. Setores urbanos com moradores (~sem_moradores)",
                "n_setores": int((~gdf_final["sem_moradores"]).sum()),
                "pop_total": int(gdf_final.loc[~gdf_final["sem_moradores"], "pop_total"].sum()),
                "motivo_filtro": "Base dos indicadores de cobertura e distribuição (pop_total > 0)",
            },
            {
                "etapa": "3b. Setores urbanos sem moradores (sem_moradores == True)",
                "n_setores": int(gdf_final["sem_moradores"].sum()),
                "pop_total": int(gdf_final.loc[gdf_final["sem_moradores"], "pop_total"].sum()),
                "motivo_filtro": "Mantidos na camada com flag sem_moradores (0 habitantes)",
            },
            {
                "etapa": "4a. Recorte: Favelas e Comunidades Urbanas (is_fcu == True)",
                "n_setores": int(gdf_final["is_fcu"].sum()),
                "pop_total": int(gdf_final.loc[gdf_final["is_fcu"], "pop_total"].sum()),
                "motivo_filtro": (
                    "Subconjunto urbano com CD_FCU válido (coincide 100% com CD_TIPO == '1')"
                ),
            },
            {
                "etapa": "4b. Recorte: Demais setores urbanos (is_fcu == False)",
                "n_setores": int((~gdf_final["is_fcu"]).sum()),
                "pop_total": int(gdf_final.loc[~gdf_final["is_fcu"], "pop_total"].sum()),
                "motivo_filtro": "Subconjunto urbano fora de FCU",
            },
        ]
    )

    mask_hab = ~gdf_final["sem_moradores"]
    n_hab = int(mask_hab.sum())
    pop_hab = int(gdf_final.loc[mask_hab, "pop_total"].sum())

    grupos_info = [
        ("População residente", pd.Series(False, index=gdf_final.index), "pop_total"),
        ("Renda do responsável", gdf_final["sigilo_renda"], None),
        ("Idade de 0 a 14 anos", gdf_final["sigilo_0_14"], "pop_0_14"),
        ("Idade de 60 anos ou mais", gdf_final["sigilo_60_mais"], "pop_60_mais"),
        (
            "Qualquer variável sob sigilo (0–14, 60+ ou renda)",
            gdf_final["sigilo_0_14"] | gdf_final["sigilo_60_mais"] | gdf_final["sigilo_renda"],
            None,
        ),
    ]
    linhas_cob = []
    for nome_grp, flag_s, col_soma in grupos_info:
        mask_valido = mask_hab & (~flag_s)
        mask_sigilo = mask_hab & flag_s
        n_validos = int(mask_valido.sum())
        n_sigilo = int(mask_sigilo.sum())
        pop_validos = int(gdf_final.loc[mask_valido, "pop_total"].sum())
        pop_sigilo = int(gdf_final.loc[mask_sigilo, "pop_total"].sum())
        soma_grupo = (
            int(gdf_final.loc[mask_valido, col_soma].sum()) if col_soma is not None else None
        )
        linhas_cob.append(
            {
                "variavel": nome_grp,
                "setores_com_moradores": n_hab,
                "setores_com_dado": n_validos,
                "setores_sem_dado_sigilo": n_sigilo,
                "pct_setores_sem_dado": round(100.0 * n_sigilo / n_hab, 2) if n_hab > 0 else 0.0,
                "moradores_em_setores_com_dado": pop_validos,
                "moradores_em_setores_sem_dado": pop_sigilo,
                "pct_moradores_sem_dado": (
                    round(100.0 * pop_sigilo / pop_hab, 2) if pop_hab > 0 else 0.0
                ),
                "soma_pessoas_do_recorte": soma_grupo,
            }
        )
    df_cobertura = pd.DataFrame(linhas_cob)

    return gdf_final, df_funil, df_cobertura
