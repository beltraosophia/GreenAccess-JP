"""Testes unitários para leitura, tratamento de sigilo por grupo e validação do Censo 2022."""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from greenaccess_jp import censo, config, dataset


def test_avaliar_sigilo_grupo_independente() -> None:
    """Garante que 'X' em uma faixa etária afeta apenas o próprio grupo e não gera soma parcial."""
    df = pd.DataFrame(
        {
            "CD_SETOR": [
                "250750705000001",
                "250750705000002",
                "250750705000003",
                "250750705000004",
            ],
            "V01031": ["10", "X", "15", np.nan],
            "V01032": ["20", "25", "30", np.nan],
            "V01033": ["30", "35", "45", np.nan],
            "V01040": ["12", "18", "X", np.nan],
            "V01041": ["8", "12", "10", np.nan],
            "V06004": ["2500.50", "1800,25", "3100.00", np.nan],
        }
    )

    pop_0_14, sigilo_0_14 = censo.avaliar_sigilo_grupo(df, config.COLS_IDADE_0_14)
    pop_60_mais, sigilo_60_mais = censo.avaliar_sigilo_grupo(df, config.COLS_IDADE_60_MAIS)
    renda, sigilo_renda = censo.avaliar_sigilo_grupo(df, (config.COL_RENDA_MEDIA_RESP,))

    # Linha 0: todos válidos
    assert not sigilo_0_14.iloc[0]
    assert pop_0_14.iloc[0] == 60.0
    assert not sigilo_60_mais.iloc[0]
    assert pop_60_mais.iloc[0] == 20.0
    assert not sigilo_renda.iloc[0]
    assert np.isclose(renda.iloc[0], 2500.50)

    # Linha 1: sigilo em 0-14 ('X' em V01031), mas 60+ e renda válidos
    assert sigilo_0_14.iloc[1]
    assert np.isnan(pop_0_14.iloc[1])
    assert not sigilo_60_mais.iloc[1]
    assert pop_60_mais.iloc[1] == 30.0
    assert not sigilo_renda.iloc[1]
    assert np.isclose(renda.iloc[1], 1800.25)

    # Linha 2: sigilo em 60+ ('X' em V01040), mas 0-14 e renda válidos
    assert not sigilo_0_14.iloc[2]
    assert pop_0_14.iloc[2] == 90.0
    assert sigilo_60_mais.iloc[2]
    assert np.isnan(pop_60_mais.iloc[2])
    assert not sigilo_renda.iloc[2]
    assert np.isclose(renda.iloc[2], 3100.00)

    # Linha 3: setor ausente no CSV (NaN em todas as colunas) -> todas as flags True
    assert sigilo_0_14.iloc[3]
    assert sigilo_60_mais.iloc[3]
    assert sigilo_renda.iloc[3]
    assert np.isnan(pop_0_14.iloc[3])
    assert np.isnan(pop_60_mais.iloc[3])
    assert np.isnan(renda.iloc[3])


def test_limpar_texto_opcional_ponto_e_nulo() -> None:
    """Verifica que '.' (padrão da malha do IBGE para ausente) e NaN viram valor_padrao."""
    s_fcu = pd.Series([".", "25075070081", None, "-", ""])
    limpa_fcu = censo.limpar_texto_opcional(s_fcu, valor_padrao=None)
    assert limpa_fcu.isna().tolist() == [True, False, True, True, True]
    assert limpa_fcu.iloc[1] == "25075070081"

    s_bairro = pd.Series(["Manaíra", np.nan, "."])
    limpa_bairro = censo.limpar_texto_opcional(s_bairro, valor_padrao=config.BAIRRO_NULO_ROTULO)
    assert limpa_bairro.tolist() == [
        "Manaíra",
        config.BAIRRO_NULO_ROTULO,
        config.BAIRRO_NULO_ROTULO,
    ]


def test_construir_camada_setores_urbanos_sintetico() -> None:
    gdf_malha = gpd.GeoDataFrame(
        {
            "CD_SETOR": ["250750705000001", "250750705000002", "250750705000003"],
            "CD_MUN": ["2507507", "2507507", "2507507"],
            "NM_MUN": ["João Pessoa", "João Pessoa", "João Pessoa"],
            "SITUACAO": ["Urbana", "Urbana", "Rural"],
            "CD_SIT": ["1", "1", "8"],
            "CD_TIPO": ["0", "1", "0"],
            "AREA_KM2": [0.5, 0.2, 5.0],
            "CD_BAIRRO": ["2507507001", ".", "."],
            "NM_BAIRRO": ["Centro", np.nan, np.nan],
            "CD_FCU": [".", "25075070001", "."],
            "NM_FCU": [np.nan, "Comunidade A", np.nan],
            "v0001": [500, 0, 120],
            "v0002": [200, 0, 45],
            "v0007": [180, 0, 40],
        },
        geometry=[
            box(-34.88, -7.12, -34.87, -7.11),
            box(-34.87, -7.12, -34.86, -7.11),
            box(-34.95, -7.20, -34.90, -7.15),
        ],
        crs="EPSG:4674",
    )

    df_demo = pd.DataFrame(
        {
            "CD_SETOR": ["250750705000001"],
            "V01006": ["500"],
            "V01031": ["30"],
            "V01032": ["35"],
            "V01033": ["40"],
            "V01040": ["50"],
            "V01041": ["X"],
        }
    )

    df_renda = pd.DataFrame(
        {
            "CD_SETOR": ["250750705000001"],
            "V06001": ["180"],
            "V06002": ["500"],
            "V06004": ["2400.00"],
        }
    )

    gdf_urb, df_funil, df_cob = censo.construir_camada_setores_urbanos(
        gdf_malha, df_demo, df_renda
    )

    assert len(gdf_urb) == 2
    assert gdf_urb.crs is not None and gdf_urb.crs.to_string() == config.CRS_METRICO
    assert (gdf_urb["CD_SETOR"].str.len() == 15).all()
    assert gdf_urb["CD_SETOR"].is_unique

    # Setor 1: com moradores, não FCU, 0-14 válido, 60+ sob sigilo ('X'), renda válida
    s1 = gdf_urb.loc[gdf_urb["CD_SETOR"] == "250750705000001"].iloc[0]
    assert not s1["sem_moradores"]
    assert not s1["is_fcu"]
    assert not s1["sigilo_0_14"] and s1["pop_0_14"] == 105.0
    assert s1["sigilo_60_mais"] and np.isnan(s1["pop_60_mais"])
    assert not s1["sigilo_renda"] and s1["renda_media_resp"] == 2400.0

    # Setor 2: FCU, ausente no CSV por ter 0 moradores -> sem_moradores True e sigilo_* False
    s2 = gdf_urb.loc[gdf_urb["CD_SETOR"] == "250750705000002"].iloc[0]
    assert s2["sem_moradores"]
    assert s2["is_fcu"]
    assert s2["NM_BAIRRO"] == config.BAIRRO_NULO_ROTULO
    assert not s2["sigilo_0_14"] and not s2["sigilo_60_mais"] and not s2["sigilo_renda"]
    assert np.isnan(s2["pop_0_14"])
    assert np.isnan(s2["pop_60_mais"])
    assert np.isnan(s2["renda_media_resp"])
    assert len(df_funil) == 7
    assert len(df_cob) == 5
    # Denominador de cobertura deve ser apenas os setores com moradores (1 setor no teste)
    assert (df_cob["setores_com_moradores"] == 1).all()


def test_manifesto_e_cache_sha256(tmp_path: Path) -> None:
    arq = tmp_path / "exemplo.txt"
    arq.write_text("conteudo-teste", encoding="utf-8")
    sha = dataset.calcular_sha256(arq)
    manifest_file = tmp_path / "manifest.json"

    dataset.salvar_manifesto(
        {
            "arquivos": {
                "exemplo.txt": {
                    "nome_arquivo": "exemplo.txt",
                    "url": "https://exemplo.org/exemplo.txt",
                    "tamanho_bytes": arq.stat().st_size,
                    "sha256": sha,
                }
            }
        },
        manifest_path=manifest_file,
    )
    assert dataset.cache_valido(
        destino=arq,
        url="https://exemplo.org/exemplo.txt",
        manifest_path=manifest_file,
    )
    assert not dataset.cache_valido(
        destino=arq,
        url="https://exemplo.org/outra-url.txt",
        manifest_path=manifest_file,
    )

