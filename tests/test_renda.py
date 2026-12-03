"""Testes unitários e de consistência da análise por renda e proximidade."""

import numpy as np
import pandas as pd
import pytest

from greenaccess_jp import renda


def test_quintis_populacoes_desiguais_e_corte_atravessado() -> None:
    df = pd.DataFrame(
        {
            "CD_SETOR": ["s5", "s1", "s4", "s3", "s2"],
            "pop_total": [200, 250, 200, 250, 100],
            "sem_moradores": [False, False, False, False, False],
            "is_fcu": [False, True, False, False, False],
            "sigilo_renda": [False, False, False, False, False],
            "renda_media_resp": [4000.0, 1000.0, 3000.0, 2000.0, 1500.0],
            "dist_min_m": [900.0, 200.0, 500.0, 850.0, 300.0],
            "faixa_distancia": [
                "acima_800",
                "ate_400",
                "400_800",
                "acima_800",
                "ate_400",
            ],
        }
    )

    classificado = renda.classificar_setores_renda(df)

    assert list(classificado["CD_SETOR"]) == ["s5", "s1", "s4", "s3", "s2"]
    assert list(classificado["faixa_distancia"]) == [
        "acima_800",
        "ate_400",
        "400_800",
        "acima_800",
        "ate_400",
    ]
    assert classificado["quintil_renda"].dtype == pd.Int64Dtype()
    assert list(classificado["quintil_renda"]) == [5, 1, 4, 3, 2]
    assert "quintil_renda" not in df.columns

    tab_cob = renda.tabela_cobertura_renda(df)
    tab_q = renda.tabela_quintis_renda(df)
    tab_fcu = renda.tabela_fcu_quintis_renda(df)
    desvios = renda.verificar_renda(
        df,
        tab_cob,
        tab_q,
        tab_fcu,
        df_classificado=classificado,
    )

    assert list(tab_q["pct_pop_base"]) == pytest.approx([25.0, 10.0, 25.0, 20.0, 20.0])
    assert list(desvios) == pytest.approx([5.0, -10.0, 5.0, 0.0, 0.0])


def test_empate_de_renda_no_mesmo_quintil() -> None:
    df = pd.DataFrame(
        {
            "CD_SETOR": ["s1", "s2", "s3", "s4", "s5", "s6"],
            "pop_total": [100, 120, 180, 150, 250, 200],
            "sem_moradores": [False] * 6,
            "is_fcu": [False] * 6,
            "sigilo_renda": [False] * 6,
            "renda_media_resp": [1000.0, 2000.0, 2000.0, 3000.0, 4000.0, 5000.0],
            "dist_min_m": [100.0] * 6,
        }
    )

    classificado = renda.classificar_setores_renda(df)

    assert list(classificado["quintil_renda"]) == [1, 2, 2, 3, 4, 5]


def test_mediana_ponderada() -> None:
    df_desigual = pd.DataFrame(
        {
            "pop_total": [50, 50, 50, 50, 800],
            "sem_moradores": [False] * 5,
            "sigilo_renda": [False] * 5,
            "renda_media_resp": [1000.0, 2000.0, 3000.0, 4000.0, 5000.0],
        }
    )
    assert renda.calcular_mediana_ponderada_renda(df_desigual) == pytest.approx(5000.0)

    df_exato = pd.DataFrame(
        {
            "pop_total": [50, 50],
            "sem_moradores": [False, False],
            "sigilo_renda": [False, False],
            "renda_media_resp": [1200.0, 2400.0],
        }
    )
    assert renda.calcular_mediana_ponderada_renda(df_exato) == pytest.approx(1200.0)

    df_empate = pd.DataFrame(
        {
            "pop_total": [30, 15, 15, 40],
            "sem_moradores": [False] * 4,
            "sigilo_renda": [False] * 4,
            "renda_media_resp": [1000.0, 2000.0, 2000.0, 3000.0],
        }
    )
    assert renda.calcular_mediana_ponderada_renda(df_empate) == pytest.approx(2000.0)


def test_limites_exatos_mediana_400_e_800_no_2x2_e_tabela() -> None:
    df = pd.DataFrame(
        {
            "CD_SETOR": ["s1", "s2", "s3", "s4", "s5"],
            "pop_total": [100, 100, 100, 100, 100],
            "sem_moradores": [False] * 5,
            "is_fcu": [False] * 5,
            "sigilo_renda": [False] * 5,
            "renda_media_resp": [1000.0, 2000.0, 3000.0, 4000.0, 5000.0],
            "dist_min_m": [400.0, 400.1, 800.0, 800.1, 900.0],
        }
    )

    classificado = renda.classificar_setores_renda(df)
    tab_q = renda.tabela_quintis_renda(df)
    tab_2x2 = renda.tabela_renda_distancia_2x2(df)

    assert list(classificado["classe_renda_distancia"]) == [
        "renda abaixo da mediana · até 800 m",
        "renda abaixo da mediana · até 800 m",
        "renda na mediana ou acima · até 800 m",
        "renda na mediana ou acima · acima de 800 m",
        "renda na mediana ou acima · acima de 800 m",
    ]
    assert list(tab_q["pop_acima_400"]) == [0, 100, 100, 100, 100]
    assert list(tab_q["pop_acima_800"]) == [0, 0, 0, 100, 100]
    assert list(tab_2x2["n_setores"]) == [2, 0, 1, 2]
    assert list(tab_2x2["pop_base"]) == [200, 0, 100, 200]
    assert list(tab_2x2["pct_pop_base"]) == pytest.approx([40.0, 0.0, 20.0, 40.0])


def test_exclusao_sigilo_e_sem_moradores_somam_total() -> None:
    df = pd.DataFrame(
        {
            "CD_SETOR": ["b1", "b2", "b3", "b4", "b5", "sig", "v1", "v2"],
            "pop_total": [100, 100, 100, 100, 100, 80, 0, 0],
            "sem_moradores": [False, False, False, False, False, False, True, True],
            "is_fcu": [False, True, False, False, False, True, False, False],
            "sigilo_renda": [False, False, False, False, False, True, False, True],
            "renda_media_resp": [1000.0, 2000.0, 3000.0, 4000.0, 5000.0, np.nan, np.nan, np.nan],
            "dist_min_m": [100.0, 500.0, 900.0, 200.0, 850.0, 900.0, 1000.0, 1000.0],
        }
    )

    tab_cob = renda.tabela_cobertura_renda(df)
    classificado = renda.classificar_setores_renda(df)
    tab_q = renda.tabela_quintis_renda(df)
    tab_fcu = renda.tabela_fcu_quintis_renda(df)
    tab_2x2 = renda.tabela_renda_distancia_2x2(df)

    assert list(tab_cob["parte"]) == ["Base de renda", "Sigilo de renda", "Sem moradores"]
    assert list(tab_cob["n_setores"]) == [5, 1, 2]
    assert list(tab_cob["pop_total"]) == [500, 80, 0]
    assert tab_cob["n_setores"].sum() == 8
    assert tab_cob["pop_total"].sum() == 580

    assert classificado.loc[5:, "quintil_renda"].isna().all()
    assert classificado.loc[5:, "classe_renda_distancia"].isna().all()
    assert renda.calcular_mediana_ponderada_renda(df) == pytest.approx(3000.0)

    desvios = renda.verificar_renda(
        df,
        tab_cob,
        tab_q,
        tab_fcu,
        df_classificado=classificado,
        tabela_2x2=tab_2x2,
    )
    assert list(desvios) == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.0])


def test_setor_base_renda_nula_levanta_erro() -> None:
    df = pd.DataFrame(
        {
            "pop_total": [100, 100],
            "sem_moradores": [False, False],
            "is_fcu": [False, True],
            "sigilo_renda": [False, False],
            "renda_media_resp": [1000.0, np.nan],
            "dist_min_m": [300.0, 900.0],
        }
    )

    with pytest.raises(ValueError):
        renda.tabela_cobertura_renda(df)
    with pytest.raises(ValueError):
        renda.calcular_mediana_ponderada_renda(df)
    with pytest.raises(ValueError):
        renda.classificar_setores_renda(df)
    with pytest.raises(ValueError):
        renda.tabela_quintis_renda(df)
    with pytest.raises(ValueError):
        renda.tabela_fcu_quintis_renda(df)

    df_val = df.copy()
    df_val["renda_media_resp"] = [1000.0, 2000.0]
    tab_cob = renda.tabela_cobertura_renda(df_val)
    tab_q = renda.tabela_quintis_renda(df_val)
    tab_fcu = renda.tabela_fcu_quintis_renda(df_val)
    with pytest.raises(AssertionError):
        renda.verificar_renda(df, tab_cob, tab_q, tab_fcu)


def test_fcu_mais_demais_igual_ao_quintil() -> None:
    df = pd.DataFrame(
        {
            "CD_SETOR": ["q1_fcu", "q1_dem", "q2", "q3_fcu", "q4", "q5"],
            "pop_total": [60, 140, 200, 200, 200, 200],
            "sem_moradores": [False] * 6,
            "is_fcu": [True, False, False, True, False, False],
            "sigilo_renda": [False] * 6,
            "renda_media_resp": [900.0, 1100.0, 2000.0, 3000.0, 4000.0, 5000.0],
            "dist_min_m": [900.0, 200.0, 500.0, 600.0, 100.0, 950.0],
        }
    )

    tab_cob = renda.tabela_cobertura_renda(df)
    tab_q = renda.tabela_quintis_renda(df)
    tab_fcu = renda.tabela_fcu_quintis_renda(df)
    classificado = renda.classificar_setores_renda(df)

    assert len(tab_q) == 5
    assert len(tab_fcu) == 10
    assert set(tab_fcu["recorte"]) == {"FCU", "Demais setores urbanos"}
    assert classificado.loc[classificado["CD_SETOR"] == "q3_fcu", "quintil_renda"].iloc[0] == 3

    for q in range(1, 6):
        linha_q = tab_q.loc[tab_q["quintil_renda"] == q].iloc[0]
        sub_q = tab_fcu.loc[tab_fcu["quintil_renda"] == q]
        for col in ("n_setores", "pop_base", "pop_acima_400", "pop_acima_800"):
            assert sub_q[col].sum() == linha_q[col]

    q5_fcu = tab_fcu.loc[
        (tab_fcu["quintil_renda"] == 5) & (tab_fcu["recorte"] == "FCU")
    ].iloc[0]
    assert q5_fcu["n_setores"] == 0
    assert q5_fcu["pop_base"] == 0
    assert np.isnan(q5_fcu["pct_acima_400"])
    assert np.isnan(q5_fcu["pct_acima_800"])

    renda.verificar_renda(df, tab_cob, tab_q, tab_fcu, df_classificado=classificado)


def test_diferenca_q5_menos_q1_em_pp() -> None:
    df = pd.DataFrame(
        {
            "pop_total": [200, 200, 600, 500, 500, 200, 300],
            "sem_moradores": [False] * 7,
            "is_fcu": [False] * 7,
            "sigilo_renda": [False] * 7,
            "renda_media_resp": [1000.0, 1200.0, 2000.0, 3000.0, 4000.0, 5000.0, 5500.0],
            "dist_min_m": [500.0, 200.0, 200.0, 200.0, 200.0, 900.0, 500.0],
        }
    )
    df_classificado = renda.classificar_setores_renda(df)
    assert list(df_classificado["quintil_renda"]) == [1, 1, 2, 3, 4, 5, 5]

    tab_q = renda.tabela_quintis_renda(df)
    diffs = renda.diferenca_q5_q1_pp(tab_q)

    assert diffs["diff_pp_400"] == pytest.approx(50.0)
    assert diffs["diff_pp_800"] == pytest.approx(40.0)

    df_frac = pd.DataFrame(
        {
            "pop_total": [100, 200, 1000, 800, 1200, 100, 200, 400],
            "sem_moradores": [False] * 8,
            "is_fcu": [False] * 8,
            "sigilo_renda": [False] * 8,
            "renda_media_resp": [1000.0, 1100.0, 2000.0, 3000.0, 4000.0, 5000.0, 5200.0, 5400.0],
            "dist_min_m": [900.0, 300.0, 200.0, 200.0, 200.0, 900.0, 500.0, 100.0],
        }
    )
    df_frac_cls = renda.classificar_setores_renda(df_frac)
    assert list(df_frac_cls["quintil_renda"]) == [1, 1, 2, 3, 4, 5, 5, 5]
    tab_frac = renda.tabela_quintis_renda(df_frac)
    diffs_frac = renda.diferenca_q5_q1_pp(tab_frac)

    assert diffs_frac["diff_pp_400"] == pytest.approx(9.523809523809526)
    assert diffs_frac["diff_pp_800"] == pytest.approx(-19.047619047619047)


def test_verificar_renda_rejeita_adulteracoes_e_valida_entradas() -> None:
    df = pd.DataFrame(
        {
            "pop_total": [100, 100, 100, 100, 100],
            "sem_moradores": [False] * 5,
            "is_fcu": [True, False, True, False, False],
            "sigilo_renda": [False] * 5,
            "renda_media_resp": [1000.0, 2000.0, 3000.0, 4000.0, 5000.0],
            "dist_min_m": [200.0, 500.0, 900.0, 200.0, 900.0],
        }
    )
    tab_cob = renda.tabela_cobertura_renda(df)
    tab_q = renda.tabela_quintis_renda(df)
    tab_fcu = renda.tabela_fcu_quintis_renda(df)
    cls = renda.classificar_setores_renda(df)
    tab_2x2 = renda.tabela_renda_distancia_2x2(df)

    cob_alt = tab_cob.copy()
    cob_alt.loc[0, "n_setores"] = 4
    with pytest.raises(AssertionError):
        renda.verificar_renda(df, cob_alt, tab_q, tab_fcu)

    q_alt = tab_q.copy()
    q_alt.loc[0, "pop_base"] = 99
    with pytest.raises(AssertionError):
        renda.verificar_renda(df, tab_cob, q_alt, tab_fcu)

    fcu_alt = tab_fcu.copy()
    fcu_alt.loc[0, "n_setores"] = 99
    with pytest.raises(AssertionError):
        renda.verificar_renda(df, tab_cob, tab_q, fcu_alt)

    cls_alt = cls.copy()
    cls_alt.loc[0, "classe_renda_distancia"] = "renda na mediana ou acima · acima de 800 m"
    with pytest.raises(AssertionError):
        renda.verificar_renda(df, tab_cob, tab_q, tab_fcu, df_classificado=cls_alt)

    t2_alt = tab_2x2.copy()
    t2_alt.loc[0, "pop_base"] = 999
    with pytest.raises(AssertionError):
        renda.verificar_renda(df, tab_cob, tab_q, tab_fcu, tabela_2x2=t2_alt)

    with pytest.raises(KeyError):
        renda.classificar_setores_renda(df.drop(columns=["sigilo_renda"]))

    df_dist_neg = df.copy()
    df_dist_neg.loc[0, "dist_min_m"] = -1.0
    with pytest.raises(ValueError):
        renda.classificar_setores_renda(df_dist_neg)

    df_vazio = df.iloc[0:0].copy()
    with pytest.raises(ValueError):
        renda.calcular_mediana_ponderada_renda(df_vazio)
