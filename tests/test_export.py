"""Testes unitários para o módulo export usando exclusivamente dados sintéticos."""

from __future__ import annotations

import json
import re
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point, Polygon, box

from greenaccess_jp import cenarios_estrutura, config, equipamentos, export, indicadores, renda


def _poligono_utm(x0: float, y0: float, lado: float = 100.0) -> Polygon:
    return box(x0, y0, x0 + lado, y0 + lado)


def _dados_sinteticos_setores() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Cria pares sintéticos compatíveis de setores de renda e estruturados."""
    registros = []
    # 10 setores na base de renda + 1 em sigilo de renda + 1 sem moradores = 12 setores
    for i in range(10):
        cd = f"2507507050000{i + 1:02d}"
        is_fcu = i % 2 == 0
        dist_a = 200.0 if i < 4 else (600.0 if i < 7 else 950.0)
        faixa_a = "ate_400" if dist_a <= 400 else ("400_800" if dist_a <= 800 else "acima_800")
        dist_b = dist_a + 150.0
        faixa_b = "ate_400" if dist_b <= 400 else ("400_800" if dist_b <= 800 else "acima_800")
        dist_c = dist_a + 350.0
        faixa_c = "ate_400" if dist_c <= 400 else ("400_800" if dist_c <= 800 else "acima_800")
        renda_val = 500.0 * (i + 1)
        x_p = 294500.0 + i * 150.0
        y_p = 9211500.0 + i * 150.0
        registros.append(
            {
                "CD_SETOR": cd,
                "NM_BAIRRO": "Centro" if i < 6 else "Tambiá",
                "pop_total": 100 + i * 10,
                "sem_moradores": False,
                "is_fcu": is_fcu,
                "faixa_distancia": faixa_a,
                "dist_min_m": dist_a,
                "x_ponto": x_p,
                "y_ponto": y_p,
                "pop_0_14": None if i == 1 else float(20 + i),
                "sigilo_0_14": i == 1,
                "pop_60_mais": None if i == 2 else float(15 + i),
                "sigilo_60_mais": i == 2,
                "renda_media_resp": renda_val,
                "sigilo_renda": False,
                "dist_min_m_B": dist_b,
                "faixa_distancia_B": faixa_b,
                "dist_min_m_C": dist_c,
                "faixa_distancia_C": faixa_c,
                "geometry": _poligono_utm(x_p - 50.0, y_p - 50.0),
            }
        )

    # Setor sob sigilo de renda
    registros.append(
        {
            "CD_SETOR": "250750705000011",
            "NM_BAIRRO": "Centro",
            "pop_total": 50,
            "sem_moradores": False,
            "is_fcu": True,
            "faixa_distancia": "acima_800",
            "dist_min_m": 900.0,
            "x_ponto": 296200.0,
            "y_ponto": 9213200.0,
            "pop_0_14": 10.0,
            "sigilo_0_14": False,
            "pop_60_mais": 8.0,
            "sigilo_60_mais": False,
            "renda_media_resp": None,
            "sigilo_renda": True,
            "dist_min_m_B": 950.0,
            "faixa_distancia_B": "acima_800",
            "dist_min_m_C": 1100.0,
            "faixa_distancia_C": "acima_800",
            "geometry": _poligono_utm(296150.0, 9213150.0),
        }
    )

    # Setor sem moradores
    registros.append(
        {
            "CD_SETOR": "250750705000012",
            "NM_BAIRRO": "Tambiá",
            "pop_total": 0,
            "sem_moradores": True,
            "is_fcu": True,
            "faixa_distancia": "ate_400",
            "dist_min_m": 100.0,
            "x_ponto": 296400.0,
            "y_ponto": 9213400.0,
            "pop_0_14": None,
            "sigilo_0_14": False,
            "pop_60_mais": None,
            "sigilo_60_mais": False,
            "renda_media_resp": None,
            "sigilo_renda": False,
            "dist_min_m_B": 100.0,
            "faixa_distancia_B": "ate_400",
            "dist_min_m_C": 100.0,
            "faixa_distancia_C": "ate_400",
            "geometry": _poligono_utm(296350.0, 9213350.0),
        }
    )

    gdf_base = gpd.GeoDataFrame(registros, geometry="geometry", crs=config.CRS_METRICO)
    gdf_cls = renda.classificar_setores_renda(gdf_base)

    cols_renda = [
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
        "geometry",
    ]
    cols_estrut = [
        "CD_SETOR",
        "pop_total",
        "faixa_distancia",
        "dist_min_m",
        "dist_min_m_B",
        "faixa_distancia_B",
        "dist_min_m_C",
        "faixa_distancia_C",
        "geometry",
    ]
    gdf_renda = gpd.GeoDataFrame(
        gdf_cls[cols_renda].copy(), geometry="geometry", crs=config.CRS_METRICO
    )
    gdf_estrut = gpd.GeoDataFrame(
        gdf_base[cols_estrut].iloc[::-1].reset_index(drop=True).copy(),
        geometry="geometry",
        crs=config.CRS_METRICO,
    )
    return gdf_renda, gdf_estrut


def _dados_sinteticos_espacos() -> gpd.GeoDataFrame:
    """Cria cinco espaços sintéticos cobrindo os limites das faixas de área."""
    areas = [500.0, 2499.9, 2500.0, 9999.9, 10000.0]
    nomes = ["Praça A", None, "Praça C", "Parque D", ""]
    flags = [
        (True, False, True, True),
        (False, True, False, False),
        (False, False, False, False),
        (True, True, True, True),
        (False, True, True, False),
    ]
    registros = []
    for idx, (area, nome, (inf, esp, perm, ilum)) in enumerate(
        zip(areas, nomes, flags, strict=True), start=1
    ):
        x0 = 294500.0 + (idx - 1) * 300.0
        y0 = 9211500.0 + (idx - 1) * 300.0
        registros.append(
            {
                "id_espaco": idx,
                "area_m2": area,
                "nome_maior_poligono_nomeado": nome,
                "tem_infantil": inf,
                "tem_esporte": esp,
                "tem_permanencia": perm,
                "tem_iluminacao": ilum,
                "score_estrutura": int(inf) + int(esp) + int(perm) + int(ilum),
                "geometry": _poligono_utm(x0, y0, lado=60.0),
            }
        )
    return gpd.GeoDataFrame(registros, geometry="geometry", crs=config.CRS_METRICO)


def _malha_sintetica_municipio(gdf_setores: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    minx, miny, maxx, maxy = gdf_setores.total_bounds
    caixa = box(minx - 200.0, miny - 200.0, maxx + 200.0, maxy + 200.0)
    return gpd.GeoDataFrame(
        {"CD_MUN": [config.CD_MUN_JP]}, geometry=[caixa], crs=config.CRS_METRICO
    )


def test_reunir_setores_para_site_sucesso_e_erros() -> None:
    gdf_renda, gdf_estrut = _dados_sinteticos_setores()
    reunido = export.reunir_setores_para_site(gdf_renda, gdf_estrut)

    assert len(reunido) == len(gdf_renda)
    assert list(reunido.columns).count("pop_total") == 1
    assert "dist_min_m_B" in reunido.columns
    assert "quintil_renda" in reunido.columns
    assert reunido["CD_SETOR"].tolist() == gdf_renda["CD_SETOR"].tolist()

    estrut_cd_dif = gdf_estrut.copy()
    estrut_cd_dif.loc[0, "CD_SETOR"] = "999999999999999"
    with pytest.raises(ValueError, match="CD_SETOR"):
        export.reunir_setores_para_site(gdf_renda, estrut_cd_dif)

    estrut_pop_dif = gdf_estrut.copy()
    estrut_pop_dif.loc[0, "pop_total"] = int(estrut_pop_dif.loc[0, "pop_total"]) + 1
    with pytest.raises(ValueError, match="pop_total"):
        export.reunir_setores_para_site(gdf_renda, estrut_pop_dif)

    estrut_faixa_dif = gdf_estrut.copy()
    estrut_faixa_dif.loc[0, "faixa_distancia"] = (
        "ate_400" if estrut_faixa_dif.loc[0, "faixa_distancia"] != "ate_400" else "acima_800"
    )
    with pytest.raises(ValueError, match="faixa_distancia"):
        export.reunir_setores_para_site(gdf_renda, estrut_faixa_dif)


def test_montar_pontos_setores_regras_e_reprojecao() -> None:
    gdf_renda, gdf_estrut = _dados_sinteticos_setores()
    reunido = export.reunir_setores_para_site(gdf_renda, gdf_estrut)
    # Força empate em pop_total para testar desempate por cd_setor
    reunido.loc[reunido["CD_SETOR"] == "250750705000001", "pop_total"] = 110
    reunido.loc[reunido["CD_SETOR"] == "250750705000002", "pop_total"] = 110

    pontos = export.montar_pontos_setores(reunido)
    assert len(pontos) == 11
    assert "250750705000012" not in set(pontos["cd_setor"])

    pares = list(zip(pontos["pessoas"].tolist(), pontos["cd_setor"].tolist(), strict=True))
    assert pares == sorted(pares, key=lambda x: (-x[0], x[1]))
    idx_1 = pontos.index[pontos["cd_setor"] == "250750705000001"][0]
    idx_2 = pontos.index[pontos["cd_setor"] == "250750705000002"][0]
    assert idx_1 < idx_2

    sigilo_renda_row = pontos.loc[pontos["cd_setor"] == "250750705000011"].iloc[0]
    assert sigilo_renda_row["quintil"] is None
    assert sigilo_renda_row["classe_renda"] is None

    sigilo_0_14_row = pontos.loc[pontos["cd_setor"] == "250750705000002"].iloc[0]
    assert sigilo_0_14_row["pessoas_0_14"] is None

    sigilo_60_row = pontos.loc[pontos["cd_setor"] == "250750705000003"].iloc[0]
    assert sigilo_60_row["pessoas_60_mais"] is None

    # Coordenada sintética UTM 25S em João Pessoa (294500, 9211500) -> faixa esperada em WGS84
    lon = float(pontos.geometry.x.iloc[0])
    lat = float(pontos.geometry.y.iloc[0])
    assert -35.0 <= lon <= -34.7
    assert -7.3 <= lat <= -7.0

    reunido_invalido = reunido.copy()
    reunido_invalido.loc[0, "classe_renda_distancia"] = "valor desconhecido"
    with pytest.raises(ValueError, match="Classe de renda desconhecida"):
        export.montar_pontos_setores(reunido_invalido)


def test_montar_contorno_fcu_e_limite_municipal() -> None:
    gdf_renda, gdf_estrut = _dados_sinteticos_setores()
    reunido = export.reunir_setores_para_site(gdf_renda, gdf_estrut)

    contorno = export.montar_contorno_fcu(reunido)
    assert str(contorno.crs).endswith("4326")
    assert list(contorno.columns) == ["cd_setor", "bairro", "geometry"]
    assert "250750705000012" not in set(contorno["cd_setor"])
    assert len(contorno) == int((reunido["is_fcu"] & ~reunido["sem_moradores"]).sum())
    assert contorno.geometry.is_valid.all()

    malha = _malha_sintetica_municipio(reunido)
    limite = export.montar_limite_municipal(malha)
    assert len(limite) == 1
    assert str(limite.crs).endswith("4326")
    assert limite.geometry.iloc[0].geom_type in {"Polygon", "MultiPolygon"}

    malha_ponto = gpd.GeoDataFrame(geometry=[Point(295000.0, 9212000.0)], crs=config.CRS_METRICO)
    with pytest.raises(ValueError, match="poligonais"):
        export.montar_limite_municipal(malha_ponto)


def test_montar_espacos_limites_faixa_area_e_nome_nulo() -> None:
    gdf_esp = _dados_sinteticos_espacos()
    esp = export.montar_espacos(gdf_esp)

    assert len(esp) == 5
    assert esp.loc[esp["id"] == 1, "faixa_area"].iloc[0] == "500 a menos de 2.500 m²"
    assert esp.loc[esp["id"] == 2, "faixa_area"].iloc[0] == "500 a menos de 2.500 m²"
    assert esp.loc[esp["id"] == 3, "faixa_area"].iloc[0] == "2.500 a menos de 10.000 m²"
    assert esp.loc[esp["id"] == 4, "faixa_area"].iloc[0] == "2.500 a menos de 10.000 m²"
    assert esp.loc[esp["id"] == 5, "faixa_area"].iloc[0] == "10.000 m² ou mais"

    assert esp.loc[esp["id"] == 2, "nome"].iloc[0] is None
    assert esp.loc[esp["id"] == 5, "nome"].iloc[0] is None
    assert esp.loc[esp["id"] == 1, "nome"].iloc[0] == "Praça A"
    assert esp.loc[esp["id"] == 4, "tipos"].iloc[0] == 4


def test_montar_bairros_ordenacao_e_validacao_soma() -> None:
    df = pd.DataFrame(
        {
            "NM_BAIRRO": ["Bairro B", "Bairro A", "Bairro C"],
            "n_setores": [2, 3, 1],
            "pop_base": [200, 300, 100],
            "pop_acima_400": [150, 200, 50],
            "pct_acima_400": [75.0, 66.67, 50.0],
            "pop_acima_800": [100, 100, 10],
            "pct_acima_800": [50.0, 33.33, 10.0],
        }
    )
    lista = export.montar_bairros(df, populacao_base=600)
    assert [item["bairro"] for item in lista] == ["Bairro A", "Bairro B", "Bairro C"]
    assert lista[0]["pct_acima_400"] == 66.67

    with pytest.raises(ValueError, match="difere"):
        export.montar_bairros(df, populacao_base=601)


def test_gravar_geojson_e_gravar_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    docs_data = tmp_path / "docs" / "data"
    monkeypatch.setattr(config, "DOCS_DATA_DIR", docs_data)

    destino_json = docs_data / "sub" / "resumo.json"
    obj = {"cidade": "João Pessoa", "pessoas": 100, "vazio": None}
    n_bytes = export.gravar_json(obj, destino_json)
    texto_json = destino_json.read_text(encoding="utf-8")
    assert n_bytes == len(texto_json.encode("utf-8"))
    assert "João Pessoa" in texto_json
    assert ": " not in texto_json
    assert ", " not in texto_json

    gdf = gpd.GeoDataFrame(
        {"cd_setor": ["250750705000001"], "quintil": pd.Series([None], dtype=object)},
        geometry=[Point(-34.87654321, -7.12345678)],
        crs=config.CRS_WEB,
    )
    destino_geo = docs_data / "camadas" / "pontos.geojson"
    n_bytes_geo = export.gravar_geojson(gdf, destino_geo)
    texto_geo = destino_geo.read_text(encoding="utf-8")
    assert n_bytes_geo == len(texto_geo.encode("utf-8"))
    assert ": " not in texto_geo
    geo_carregado = json.loads(texto_geo)
    coords = geo_carregado["features"][0]["geometry"]["coordinates"]
    assert coords == [-34.87654, -7.12346]
    assert geo_carregado["features"][0]["properties"]["quintil"] is None

    fora = tmp_path / "fora.json"
    with pytest.raises(ValueError, match="DOCS_DATA_DIR"):
        export.gravar_json({"a": 1}, fora)

    with pytest.raises(ValueError, match="caminho absoluto"):
        export.gravar_json({"caminho": "/home/usuario/arquivo.txt"}, docs_data / "abs.json")


def _escrever_csvs_sinteticos(
    pasta: Path,
    reunido: gpd.GeoDataFrame,
    gdf_espacos: gpd.GeoDataFrame,
    df_funil: pd.DataFrame,
) -> None:
    indicadores.tabela_indicadores_recortes(reunido).to_csv(
        pasta / "indicadores_recortes.csv", index=False
    )
    renda.tabela_cobertura_renda(reunido).to_csv(
        pasta / "indicadores_renda_cobertura.csv", index=False
    )
    renda.tabela_quintis_renda(reunido).to_csv(pasta / "indicadores_renda.csv", index=False)
    renda.tabela_fcu_quintis_renda(reunido).to_csv(
        pasta / "indicadores_renda_fcu.csv", index=False
    )
    renda.tabela_renda_distancia_2x2(reunido).to_csv(
        pasta / "indicadores_renda_2x2.csv", index=False
    )
    cenarios_estrutura.tabela_indicadores_cenarios(reunido).to_csv(
        pasta / "estrutura_cenarios.csv", index=False
    )
    df_funil.to_csv(pasta / "equipamentos_funil.csv", index=False)
    equipamentos.tabela_score_por_porte(gdf_espacos).to_csv(
        pasta / "estrutura_score_porte.csv", index=False
    )


def test_montar_resumo_e_verificar_contra_csv(tmp_path: Path) -> None:
    gdf_renda, gdf_estrut = _dados_sinteticos_setores()
    reunido = export.reunir_setores_para_site(gdf_renda, gdf_estrut)
    gdf_esp = _dados_sinteticos_espacos()
    gdf_esp["porte"] = [
        "Local",
        "Local",
        "de Bairro",
        "de Bairro",
        "Parque",
    ]
    df_funil = pd.DataFrame(
        {
            "categoria": list(config.CATEGORIAS_EQUIPAMENTOS),
            "n_baixados": [10, 8, 12, 6],
            "n_geometria_invalida": [0, 0, 0, 0],
            "n_geometria_valida": [10, 8, 12, 6],
            "n_assoc_0_espacos": [5, 4, 6, 3],
            "n_assoc_1_espaco": [4, 4, 5, 3],
            "n_assoc_2_mais_espacos": [1, 0, 1, 0],
            "n_associados": [5, 4, 6, 3],
            "n_pares_equipamento_espaco": [6, 4, 7, 3],
        }
    )

    _escrever_csvs_sinteticos(tmp_path, reunido, gdf_esp, df_funil)
    resumo = export.montar_resumo_indicadores(reunido, gdf_esp, df_funil_equipamentos=df_funil)
    export.verificar_resumo_contra_csv(resumo, tmp_path)

    resumo_alterado = json.loads(json.dumps(resumo))
    resumo_alterado["base"]["pessoas"] += 7
    with pytest.raises(ValueError, match="Divergência em 'base.pessoas'"):
        export.verificar_resumo_contra_csv(resumo_alterado, tmp_path)


def test_verificacoes_silenciosas_e_vocabulario_saidas(capsys: pytest.CaptureFixture[str]) -> None:
    gdf_renda, gdf_estrut = _dados_sinteticos_setores()
    reunido = export.reunir_setores_para_site(gdf_renda, gdf_estrut)
    gdf_esp = _dados_sinteticos_espacos()
    malha = _malha_sintetica_municipio(reunido)

    pontos = export.montar_pontos_setores(reunido)
    contorno = export.montar_contorno_fcu(reunido)
    espacos = export.montar_espacos(gdf_esp)
    limite = export.montar_limite_municipal(malha)

    export.verificar_limite(limite)
    export.verificar_pontos_setores(pontos, reunido, limite)
    export.verificar_espacos(espacos, gdf_esp, limite)
    capturado = capsys.readouterr()
    assert capturado.out == ""

    pontos_ruins = pontos.copy()
    pontos_ruins.loc[0, "pessoas"] = int(pontos_ruins.loc[0, "pessoas"]) + 1
    with pytest.raises(AssertionError):
        export.verificar_pontos_setores(pontos_ruins, reunido, limite)

    bairros = export.montar_bairros(
        indicadores.tabela_indicadores_bairros(reunido),
        populacao_base=int(pontos["pessoas"].sum()),
    )
    df_funil = pd.DataFrame(
        {
            "categoria": list(config.CATEGORIAS_EQUIPAMENTOS),
            "n_baixados": [1, 1, 1, 1],
            "n_geometria_invalida": [0, 0, 0, 0],
            "n_geometria_valida": [1, 1, 1, 1],
            "n_assoc_0_espacos": [0, 0, 0, 0],
            "n_assoc_1_espaco": [1, 1, 1, 1],
            "n_assoc_2_mais_espacos": [0, 0, 0, 0],
            "n_associados": [1, 1, 1, 1],
            "n_pares_equipamento_espaco": [1, 1, 1, 1],
        }
    )
    resumo = export.montar_resumo_indicadores(reunido, gdf_esp, df_funil_equipamentos=df_funil)

    chaves: set[str] = set()

    def _coletar_chaves(obj: object) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                chaves.add(str(k))
                _coletar_chaves(v)
        elif isinstance(obj, list):
            for item in obj:
                _coletar_chaves(item)

    _coletar_chaves(resumo)
    _coletar_chaves(bairros)
    for gdf_item in (pontos, contorno, espacos, limite):
        _coletar_chaves(json.loads(export._serializar_geojson_texto(gdf_item)))

    termos_proibidos = {
        "déficit",
        "deficit",
        "qualidade",
        "acesso",
        "lacuna",
        "crítico",
        "critico",
        "área verde",
        "area verde",
        "espaços verdes",
        "espacos verdes",
        "desatendid",
        "cenário",
        "cenario",
        "score",
        "categoria",
        "porte",
        "local",
        "de bairro",
        "parque",
    }
    for chave in chaves:
        chave_norm = chave.lower()
        tokens = set(re.split(r"[^a-z0-9à-ÿ]+", chave_norm))
        assert not (tokens & termos_proibidos), f"Chave proibida por token: {chave}"
        if chave_norm != "esporte":
            for termo in termos_proibidos:
                assert termo not in chave_norm, f"Termo proibido '{termo}' na chave '{chave}'"
