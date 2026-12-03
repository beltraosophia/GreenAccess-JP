"""Testes unitários das funções de proximidade espacial, faixas e indicadores ponderados."""

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point, box

from greenaccess_jp import config, plots, proximidade


def test_faixas_limites_exatos() -> None:
    valores = [
        0.0,
        400.0,
        np.nextafter(400.0, np.inf),
        800.0,
        np.nextafter(800.0, np.inf),
    ]
    esperados = ["ate_400", "ate_400", "400_800", "400_800", "acima_800"]

    cat = proximidade.classificar_faixa(valores)
    assert list(cat) == esperados
    assert cat.ordered
    assert list(cat.categories) == ["ate_400", "400_800", "acima_800"]


def test_distancia_sintetica_e_faixas() -> None:
    pts = gpd.GeoDataFrame(
        {"id_setor": ["s1", "s2", "s3"]},
        geometry=[Point(0, 0), Point(0, 0), Point(0, 0)],
        crs=config.CRS_METRICO,
    )
    esp1 = gpd.GeoDataFrame(
        {"id_espaco": [1], "area_m2": [10000.0], "geometry": [box(300, -50, 400, 50)]},
        crs=config.CRS_METRICO,
    )
    esp2 = gpd.GeoDataFrame(
        {"id_espaco": [2], "area_m2": [10000.0], "geometry": [box(400, -50, 500, 50)]},
        crs=config.CRS_METRICO,
    )
    esp3 = gpd.GeoDataFrame(
        {"id_espaco": [3], "area_m2": [10000.0], "geometry": [box(800, -50, 900, 50)]},
        crs=config.CRS_METRICO,
    )

    res1 = proximidade.distancia_ao_espaco_mais_proximo(
        pts.iloc[[0]], esp1, "id_setor", "id_espaco", "area_m2"
    )
    res2 = proximidade.distancia_ao_espaco_mais_proximo(
        pts.iloc[[1]], esp2, "id_setor", "id_espaco", "area_m2"
    )
    res3 = proximidade.distancia_ao_espaco_mais_proximo(
        pts.iloc[[2]], esp3, "id_setor", "id_espaco", "area_m2"
    )

    assert np.isclose(res1.loc[0, "dist_min_m"], 300.0)

    assert np.isclose(res2.loc[0, "dist_min_m"], 400.0)
    assert proximidade.classificar_faixa(res2["dist_min_m"])[0] == "ate_400"

    assert np.isclose(res3.loc[0, "dist_min_m"], 800.0)
    assert proximidade.classificar_faixa(res3["dist_min_m"])[0] == "400_800"


def test_ponto_dentro_do_espaco() -> None:
    pts = gpd.GeoDataFrame(
        {"id_setor": ["s_interno"]},
        geometry=[Point(50, 50)],
        crs=config.CRS_METRICO,
    )
    esp = gpd.GeoDataFrame(
        {"id_espaco": [1], "area_m2": [10000.0], "geometry": [box(0, 0, 100, 100)]},
        crs=config.CRS_METRICO,
    )

    res = proximidade.distancia_ao_espaco_mais_proximo(
        pts, esp, "id_setor", "id_espaco", "area_m2"
    )
    assert np.isclose(res.loc[0, "dist_min_m"], 0.0)
    assert res.loc[0, "id_espaco_prox"] == 1


def test_escolha_mais_proximo_tres_espacos() -> None:
    pts = gpd.GeoDataFrame(
        {"id_setor": ["s1"]},
        geometry=[Point(0, 0)],
        crs=config.CRS_METRICO,
    )

    espacos = gpd.GeoDataFrame(
        {
            "id_espaco": [1, 2, 3],
            "area_m2": [5000.0, 5000.0, 5000.0],
            "geometry": [
                box(300, -50, 400, 50),
                box(500, -50, 600, 50),
                box(900, -50, 1000, 50),
            ],
        },
        crs=config.CRS_METRICO,
    )

    res = proximidade.distancia_ao_espaco_mais_proximo(
        pts, espacos, "id_setor", "id_espaco", "area_m2"
    )
    assert res.loc[0, "id_espaco_prox"] == 1
    assert np.isclose(res.loc[0, "dist_min_m"], 300.0)
    assert res.loc[0, "n_candidatos_empate"] == 1


def test_empate_resolucao_deterministica() -> None:
    pts = gpd.GeoDataFrame(
        {"id_setor": ["s1"]},
        geometry=[Point(0, 0)],
        crs=config.CRS_METRICO,
    )

    # Desempate pela maior área quando a distância empata.
    esp_areas_dif = gpd.GeoDataFrame(
        {
            "id_espaco": [1, 2],
            "area_m2": [20000.0, 10000.0],
            "geometry": [box(300, -50, 500, 50), box(-400, -50, -300, 50)],
        },
        crs=config.CRS_METRICO,
    )

    res_a = proximidade.distancia_ao_espaco_mais_proximo(
        pts, esp_areas_dif, "id_setor", "id_espaco", "area_m2"
    )
    assert len(res_a) == 1
    assert res_a.loc[0, "id_espaco_prox"] == 1
    assert np.isclose(res_a.loc[0, "dist_min_m"], 300.0)
    assert res_a.loc[0, "n_candidatos_empate"] == 2

    # Desempate pelo menor identificador quando distância e área empatam.
    esp_areas_iguais = gpd.GeoDataFrame(
        {
            "id_espaco": [20, 10],
            "area_m2": [10000.0, 10000.0],
            "geometry": [box(300, -50, 400, 50), box(-400, -50, -300, 50)],
        },
        crs=config.CRS_METRICO,
    )

    res_b = proximidade.distancia_ao_espaco_mais_proximo(
        pts, esp_areas_iguais, "id_setor", "id_espaco", "area_m2"
    )
    assert len(res_b) == 1
    assert res_b.loc[0, "id_espaco_prox"] == 10
    assert np.isclose(res_b.loc[0, "dist_min_m"], 300.0)
    assert res_b.loc[0, "n_candidatos_empate"] == 2


def test_validacoes_e_erros() -> None:
    pts_31985 = gpd.GeoDataFrame({"id_setor": ["s1"]}, geometry=[Point(0, 0)], crs="EPSG:31985")
    esp_4326 = gpd.GeoDataFrame(
        {"id_espaco": [1], "area_m2": [1000.0], "geometry": [box(0, 0, 1, 1)]},
        crs="EPSG:4326",
    )
    esp_vazio = gpd.GeoDataFrame(
        {"id_espaco": [], "area_m2": [], "geometry": []}, crs="EPSG:31985"
    )

    with pytest.raises(ValueError, match="CRS incompatível"):
        proximidade.distancia_ao_espaco_mais_proximo(
            pts_31985, esp_4326, "id_setor", "id_espaco", "area_m2"
        )

    with pytest.raises(ValueError, match="não pode ser vazio"):
        proximidade.distancia_ao_espaco_mais_proximo(
            pts_31985, esp_vazio, "id_setor", "id_espaco", "area_m2"
        )

    with pytest.raises(ValueError, match="não podem conter valores nulos"):
        proximidade.classificar_faixa([100.0, np.nan])

    with pytest.raises(ValueError, match="não podem ser negativas"):
        proximidade.classificar_faixa([100.0, -5.0])


def test_sintetico_seis_setores_resumos_e_populacao_acima() -> None:
    df = pd.DataFrame(
        {
            "id_setor": [f"s{i}" for i in range(1, 7)],
            "dist_min_m": [100.0, 400.0, 450.0, 800.0, 850.0, 1200.0],
            "pop_total": [500, 300, 400, 200, 150, 250],
        }
    )

    df["faixa"] = proximidade.classificar_faixa(df["dist_min_m"])

    res_faixas = proximidade.resumo_faixas(df, col_pop="pop_total", col_faixa="faixa")

    linha_ate_400 = res_faixas.loc[res_faixas["faixa"] == "ate_400"].iloc[0]
    linha_400_800 = res_faixas.loc[res_faixas["faixa"] == "400_800"].iloc[0]
    linha_acima_800 = res_faixas.loc[res_faixas["faixa"] == "acima_800"].iloc[0]
    linha_total = res_faixas.loc[res_faixas["faixa"] == "Total"].iloc[0]

    assert linha_ate_400["n_setores"] == 2
    assert linha_ate_400["populacao"] == 800
    assert np.isclose(linha_ate_400["pct_pop"], 44.44)

    assert linha_400_800["n_setores"] == 2
    assert linha_400_800["populacao"] == 600
    assert np.isclose(linha_400_800["pct_pop"], 33.33)

    assert linha_acima_800["n_setores"] == 2
    assert linha_acima_800["populacao"] == 400
    assert np.isclose(linha_acima_800["pct_pop"], 22.22)

    soma_pop_faixas = (
        linha_ate_400["populacao"] + linha_400_800["populacao"] + linha_acima_800["populacao"]
    )
    assert soma_pop_faixas == 1800
    assert soma_pop_faixas == linha_total["populacao"]

    acima_400 = proximidade.populacao_acima(
        df, limiar_m=400.0, col_pop="pop_total", col_dist="dist_min_m"
    )
    assert acima_400.numerador == 1000
    assert acima_400.denominador == 1800
    assert acima_400.n_setores_numerador == 4
    assert acima_400.n_setores_denominador == 6
    assert np.isclose(acima_400.pct, 55.56)

    acima_800 = proximidade.populacao_acima(
        df, limiar_m=800.0, col_pop="pop_total", col_dist="dist_min_m"
    )
    assert acima_800.numerador == 400
    assert acima_800.denominador == 1800
    assert acima_800.n_setores_numerador == 2
    assert acima_800.n_setores_denominador == 6
    assert np.isclose(acima_800.pct, 22.22)


def test_centroides_com_fallback_quadrado_convexo() -> None:
    quadrado = box(0, 0, 100, 100)
    gdf = gpd.GeoDataFrame({"id_setor": ["s1"]}, geometry=[quadrado], crs="EPSG:31985")

    pts, usou_centroide = proximidade.centroides_com_fallback(gdf)
    assert usou_centroide.iloc[0]
    assert pts.iloc[0].equals(Point(50.0, 50.0))


def test_centroides_com_fallback_poligono_em_c() -> None:
    from shapely.geometry import Polygon

    poligono_c = Polygon(
        [(0, 0), (30, 0), (30, 10), (10, 10), (10, 20), (30, 20), (30, 30), (0, 30)]
    )
    gdf = gpd.GeoDataFrame({"id_setor": ["s_c"]}, geometry=[poligono_c], crs="EPSG:31985")

    pts, usou_centroide = proximidade.centroides_com_fallback(gdf)

    # Centroide geométrico fora do polígono côncavo exige ponto representativo.
    assert not usou_centroide.iloc[0]
    ponto_retornado = pts.iloc[0]
    assert poligono_c.covers(ponto_retornado)


def test_comparar_faixas_quatro_setores() -> None:
    faixa_base = ["ate_400", "ate_400", "400_800", "acima_800"]
    faixa_alt = ["ate_400", "ate_400", "400_800", "400_800"]
    populacao = [100, 200, 300, 400]

    res = proximidade.comparar_faixas(faixa_base, faixa_alt, populacao)
    assert res.n_setores_mudaram == 1
    assert res.populacao_mudou == 400

    tab = res.tabela_transicao
    linha_mudanca = tab.loc[
        (tab["faixa_base"] == "acima_800") & (tab["faixa_alt"] == "400_800")
    ].iloc[0]
    assert linha_mudanca["n_setores"] == 1
    assert linha_mudanca["populacao"] == 400

    linha_perm_ate_400 = tab.loc[
        (tab["faixa_base"] == "ate_400") & (tab["faixa_alt"] == "ate_400")
    ].iloc[0]
    assert linha_perm_ate_400["n_setores"] == 2
    assert linha_perm_ate_400["populacao"] == 300


def test_formatar_numero_br() -> None:
    assert proximidade.formatar_numero_br(1774) == "1.774"
    assert proximidade.formatar_numero_br(46.87, casas_decimais=2) == "46,87"
    assert proximidade.formatar_numero_br(392.8, casas_decimais=1) == "392,8"


def test_formatar_numero_br_validacao_float_sem_casas() -> None:
    # Float com valor inteiro dispensa casas decimais.
    assert proximidade.formatar_numero_br(1774.0) == "1.774"
    assert proximidade.formatar_numero_br(1774.0, casas_decimais=None) == "1.774"

    # Float não inteiro exige especificação de casas decimais.
    with pytest.raises(ValueError, match="requer especificação explícita"):
        proximidade.formatar_numero_br(46.87)

    with pytest.raises(ValueError, match="requer especificação explícita"):
        proximidade.formatar_numero_br(392.8, casas_decimais=None)


def test_comparar_faixas_tamanhos_diferentes_erro() -> None:
    faixa_base = ["ate_400", "400_800", "acima_800"]
    faixa_alt_curta = ["ate_400", "400_800"]
    populacao = [100, 200, 300]

    with pytest.raises(ValueError, match="mesmo tamanho"):
        proximidade.comparar_faixas(faixa_base, faixa_alt_curta, populacao)

    pop_curta = [100, 200]
    faixa_alt = ["ate_400", "400_800", "acima_800"]
    with pytest.raises(ValueError, match="mesmo tamanho"):
        proximidade.comparar_faixas(faixa_base, faixa_alt, pop_curta)


def test_ecdf_ponderada() -> None:
    valores = [100, 400, 400, 900]
    pesos = [1, 1, 2, 4]

    x, y = proximidade.ecdf_ponderada(valores, pesos)
    np.testing.assert_allclose(x, np.array([100.0, 400.0, 900.0]))
    np.testing.assert_allclose(y, np.array([0.125, 0.5, 1.0]))

    with pytest.raises(ValueError, match="mesmo tamanho"):
        proximidade.ecdf_ponderada([100, 200], [1])

    with pytest.raises(ValueError, match="NaN"):
        proximidade.ecdf_ponderada([100, np.nan], [1, 2])

    with pytest.raises(ValueError, match="NaN"):
        proximidade.ecdf_ponderada([100, 200], [1, np.nan])


def test_cobertura_territorial_sintetica() -> None:
    espaco = box(0, 0, 100, 100)
    area_ref = box(0, 0, 100, 1000)
    gdf_espaco = gpd.GeoDataFrame({"id_espaco": [1]}, geometry=[espaco], crs="EPSG:31985")

    res = proximidade.cobertura_territorial(
        gdf_espaco, limiares=(400.0, 800.0), area_referencia=area_ref, quad_segs=16
    )

    assert res["ate_400"]["area_m2"] == pytest.approx(50000.0, abs=1.0)
    assert res["400_800"]["area_m2"] == pytest.approx(40000.0, abs=1.0)
    assert res["acima_800"]["area_m2"] == pytest.approx(10000.0, abs=1.0)

    area_total = (
        res["ate_400"]["area_m2"] + res["400_800"]["area_m2"] + res["acima_800"]["area_m2"]
    )
    assert area_total == pytest.approx(100000.0, abs=1.0)


def test_cobertura_territorial_espacos_vazio() -> None:
    espacos_vazio = gpd.GeoDataFrame({"id_espaco": []}, geometry=[], crs="EPSG:31985")
    area_ref = box(0, 0, 100, 1000)

    with pytest.raises(ValueError, match="não pode ser vazio"):
        proximidade.cobertura_territorial(espacos_vazio, (400.0, 800.0), area_ref)


def test_populacao_acima_de_limiares() -> None:
    distancias = [0.0, 400.0, 400.5, 800.0, 800.5, 1500.0, 5000.0]
    populacoes = [1, 2, 3, 4, 5, 6, 7]
    limiares = (400.0, 800.0, 1500.0)

    df_escada = proximidade.populacao_acima_de_limiares(distancias, populacoes, limiares=limiares)

    assert len(df_escada) == 3
    assert list(df_escada["limiar_m"]) == [400.0, 800.0, 1500.0]
    assert list(df_escada["populacao"]) == [25, 18, 7]
    assert list(df_escada["n_setores"]) == [5, 3, 1]

    assert df_escada["populacao"].is_monotonic_decreasing

    assert df_escada.loc[0, "pct"] == pytest.approx((25.0 / 28.0) * 100.0)
    assert df_escada.loc[1, "pct"] == pytest.approx((18.0 / 28.0) * 100.0)
    assert df_escada.loc[2, "pct"] == pytest.approx(25.0)


def test_populacao_acima_de_limiares_validacoes() -> None:
    distancias = [100.0, 500.0]
    populacoes = [10, 20]

    with pytest.raises(ValueError, match="NaN"):
        proximidade.populacao_acima_de_limiares([100.0, np.nan], populacoes)

    with pytest.raises(ValueError, match="negativ"):
        proximidade.populacao_acima_de_limiares(distancias, [10, -5])

    with pytest.raises(ValueError, match="tamanho"):
        proximidade.populacao_acima_de_limiares([100.0], populacoes)

    with pytest.raises(ValueError, match="estritamente crescentes"):
        proximidade.populacao_acima_de_limiares(distancias, populacoes, limiares=(800.0, 400.0))

    with pytest.raises(ValueError, match="estritamente positivo"):
        proximidade.populacao_acima_de_limiares(distancias, populacoes, limiares=(0.0, 400.0))

    with pytest.raises(ValueError, match="estritamente maior que zero"):
        proximidade.populacao_acima_de_limiares(distancias, [0, 0])


def test_verificar_texto_figura_minima_valida() -> None:
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    fig.subplots_adjust(bottom=0.20)
    ax.text(0.5, 0.5, "Rótulo de teste", fontsize=10.0, ha="center", va="center")
    fig.text(
        0.05,
        0.03,
        f"Fonte: Censo 2022 {config.COL_POP_MALHA}.",
        fontsize=8.0,
        ha="left",
        va="bottom",
    )
    try:
        plots.verificar_texto_figura(fig)
    finally:
        plt.close(fig)


def test_verificar_texto_figura_falhas_limites_e_epsg() -> None:
    fig1, ax1 = plt.subplots(figsize=(6.0, 4.0))
    ax1.text(1.5, 0.5, "Texto extrapolando limite", fontsize=10.0)
    try:
        with pytest.raises(ValueError, match="limite"):
            plots.verificar_texto_figura(fig1)
    finally:
        plt.close(fig1)

    fig2, ax2 = plt.subplots(figsize=(6.0, 4.0))
    fig2.subplots_adjust(bottom=0.20)
    ax2.text(0.5, 0.5, "Rótulo de teste", fontsize=10.0)
    fig2.text(0.05, 0.03, "Fonte: Projeção EPSG:31985", fontsize=8.0)
    try:
        with pytest.raises(ValueError, match="EPSG"):
            plots.verificar_texto_figura(fig2)
    finally:
        plt.close(fig2)


def test_raio_proporcional() -> None:
    populacoes = [1, 4, 9]
    raios = plots.raio_proporcional(populacoes, pop_maxima=9, raio_maximo=3)
    np.testing.assert_allclose(raios, np.array([1.0, 2.0, 3.0]))

    areas = np.pi * (raios**2)
    razoes = areas / np.array(populacoes, dtype=float)
    np.testing.assert_allclose(razoes, np.array([np.pi, np.pi, np.pi]))

    with pytest.raises(ValueError, match="NaN"):
        plots.raio_proporcional([1, np.nan], pop_maxima=9, raio_maximo=3)
    with pytest.raises(ValueError, match="NaN"):
        plots.raio_proporcional([1, 4], pop_maxima=np.nan, raio_maximo=3)
    with pytest.raises(ValueError, match="NaN"):
        plots.raio_proporcional([1, 4], pop_maxima=9, raio_maximo=np.nan)

    with pytest.raises(ValueError, match="negativa"):
        plots.raio_proporcional([1, -4, 9], pop_maxima=9, raio_maximo=3)

    with pytest.raises(ValueError, match="maior que zero"):
        plots.raio_proporcional([1, 4], pop_maxima=0, raio_maximo=3)
    with pytest.raises(ValueError, match="maior que zero"):
        plots.raio_proporcional([1, 4], pop_maxima=-9, raio_maximo=3)

    with pytest.raises(ValueError, match="maior que zero"):
        plots.raio_proporcional([1, 4], pop_maxima=9, raio_maximo=0)
    with pytest.raises(ValueError, match="maior que zero"):
        plots.raio_proporcional([1, 4], pop_maxima=9, raio_maximo=-3)


def test_valores_chave_tamanho() -> None:
    assert plots.valores_chave_tamanho(3200) == [200, 500, 1000, 2000]
    assert plots.valores_chave_tamanho(5000) == [500, 1000, 2000, 5000]
    assert plots.valores_chave_tamanho(999) == [50, 100, 200, 500]
    assert plots.valores_chave_tamanho(1000) == [100, 200, 500, 1000]
    assert plots.valores_chave_tamanho(10) == [1, 2, 5, 10]

    # Abaixo de 10 não há quatro valores inteiros na sequência 1-2-5.
    with pytest.raises(ValueError):
        plots.valores_chave_tamanho(9)


def test_cobertura_territorial_sintetica_tres_faixas() -> None:
    espaco = box(0, 0, 100, 200)
    area_ref = box(0, 0, 100, 1200)
    gdf_espaco = gpd.GeoDataFrame({"id_espaco": [1]}, geometry=[espaco], crs="EPSG:31985")

    res = proximidade.cobertura_territorial(
        gdf_espaco, limiares=(400.0, 800.0), area_referencia=area_ref, quad_segs=16
    )

    assert res["ate_400"]["area_m2"] == pytest.approx(60000.0, abs=1.0)
    assert res["400_800"]["area_m2"] == pytest.approx(40000.0, abs=1.0)
    assert res["acima_800"]["area_m2"] == pytest.approx(20000.0, abs=1.0)

    area_total = (
        res["ate_400"]["area_m2"] + res["400_800"]["area_m2"] + res["acima_800"]["area_m2"]
    )
    assert area_total == pytest.approx(120000.0, abs=1.0)

    tol_intersecao_m2 = 1e-3
    g_400 = res["ate_400"].geometria
    g_800 = res["400_800"].geometria
    g_acima = res["acima_800"].geometria
    assert g_400.intersection(g_800).area < tol_intersecao_m2
    assert g_400.intersection(g_acima).area < tol_intersecao_m2
    assert g_800.intersection(g_acima).area < tol_intersecao_m2


def test_setores_fora_da_area_urbana_sintetico() -> None:
    poly_u1 = box(0, 0, 100, 100)
    poly_u2 = box(100, 0, 200, 200)
    poly_r1 = box(300, 0, 500, 300)

    gdf_malha = gpd.GeoDataFrame(
        {"CD_SETOR": ["U1", "U2", "R1"]},
        geometry=[poly_u1, poly_u2, poly_r1],
        crs="EPSG:31985",
    )
    gdf_urb = gpd.GeoDataFrame(
        {"CD_SETOR": ["U1", "U2"]},
        geometry=[poly_u1, poly_u2],
        crs="EPSG:31985",
    )

    res = proximidade.setores_fora_da_area_urbana(gdf_malha, gdf_urb)
    assert res["n_setores"] == 1
    assert res["area_m2"] == pytest.approx(60000.0, abs=0.1)
    assert res["area_km2"] == pytest.approx(0.06, abs=1e-5)
    assert res["cd_setores"] == ["R1"]


def test_setores_fora_da_area_urbana_dados_reais() -> None:
    caminho_setores = config.INTERIM_DIR / "setores_urbanos_31985.gpkg"
    caminho_malha = config.RAW_DIR / config.IBGE_MALHA_PB_FILENAME
    if not (caminho_setores.exists() and caminho_malha.exists()):
        pytest.skip("Arquivos de dados não disponíveis.")

    gdf_setores = gpd.read_file(caminho_setores)
    gdf_raw_pb = gpd.read_file(caminho_malha)
    gdf_malha_mun = gdf_raw_pb[
        gdf_raw_pb["CD_MUN"].astype(str).str.startswith(config.CD_MUN_JP)
    ].to_crs(config.CRS_METRICO)

    res = proximidade.setores_fora_da_area_urbana(gdf_malha_mun, gdf_setores)
    uniao_urbana = gdf_setores.to_crs(config.CRS_METRICO).union_all()
    pontos = gdf_malha_mun.geometry.representative_point()
    fora = gdf_malha_mun.loc[~pontos.within(uniao_urbana)]
    assert res["n_setores"] == len(fora)
    assert res["area_m2"] == pytest.approx(float(fora.geometry.area.sum()), rel=1e-9)
    assert res["area_km2"] == pytest.approx(res["area_m2"] / 1e6, rel=1e-12)

