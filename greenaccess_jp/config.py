"""Constantes, caminhos, sistemas de referência e parâmetros do projeto GreenAccess-JP."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
EXTERNAL_DIR = DATA_DIR / "external"
REFERENCES_DIR = ROOT_DIR / "references"
REPORTS_FIGURES_DIR = ROOT_DIR / "reports" / "figures"
DOCS_DIR = ROOT_DIR / "docs"
DOCS_DATA_DIR = DOCS_DIR / "data"
DOCS_FIGURES_DIR = DOCS_DIR / "figures"

MANIFEST_PATH = RAW_DIR / "manifest.json"
FIGURAS_JSON_PATH = REPORTS_FIGURES_DIR / "figuras.json"


def caminho_relativo(caminho: Path | str) -> str:
    """Retorna o caminho relativo à raiz do projeto (ROOT_DIR)."""
    p = Path(caminho)
    if not p.is_absolute():
        return p.as_posix()
    try:
        return p.resolve().relative_to(ROOT_DIR.resolve()).as_posix()
    except ValueError:
        return p.name


def resolver_caminho(caminho: Path | str) -> Path:
    """Resolve um caminho relativo à raiz do projeto para leitura/escrita em disco."""
    p = Path(caminho)
    return p if p.is_absolute() else ROOT_DIR / p


CRS_METRICO = "EPSG:31985"  # SIRGAS 2000 / UTM zone 25S
CRS_WEB = "EPSG:4326"  # WGS 84 (apenas para exportação WebGIS)

CD_MUN_JP = "2507507"
UF_SIGLA = "PB"
N_SETORES_URBANOS_CONFERENCIA = 1774
BAIRRO_NULO_ROTULO = "Sem bairro (IBGE)"

IBGE_CENSO_2022_ROOT_URL = "https://ftp.ibge.gov.br/Censos/Censo_Demografico_2022/"
IBGE_CENSO_2022_BASE_URL = (
    f"{IBGE_CENSO_2022_ROOT_URL}Agregados_por_Setores_Censitarios/"
)
IBGE_CENSO_2022_RENDA_BASE_URL = (
    f"{IBGE_CENSO_2022_ROOT_URL}Agregados_por_Setores_Censitarios_Rendimento_do_Responsavel/"
)

IBGE_MALHA_PB_FILENAME = "PB_setores_CD2022.gpkg"
IBGE_MALHA_PB_URL = (
    f"{IBGE_CENSO_2022_BASE_URL}malha_com_atributos/setores/gpkg/UF/PB/{IBGE_MALHA_PB_FILENAME}"
)

IBGE_DEMOGRAFIA_ZIP_FILENAME = "Agregados_por_setores_demografia_BR.zip"
IBGE_DEMOGRAFIA_ZIP_URL = (
    f"{IBGE_CENSO_2022_BASE_URL}Agregados_por_Setor_csv/{IBGE_DEMOGRAFIA_ZIP_FILENAME}"
)

IBGE_RENDA_ZIP_FILENAME = "Agregados_por_setores_renda_responsavel_BR_20260508_csv.zip"
IBGE_RENDA_ZIP_URL = f"{IBGE_CENSO_2022_RENDA_BASE_URL}{IBGE_RENDA_ZIP_FILENAME}"

IBGE_DICIONARIOS_URLS = {
    "Dicionario_de_dados_malha_agregados.xlsx": (
        f"{IBGE_CENSO_2022_BASE_URL}malha_com_atributos/Dicionario_de_dados_malha_agregados.xlsx"
    ),
    "dicionario_de_dados_agregados_por_setores_censitarios_20260520.xlsx": (
        f"{IBGE_CENSO_2022_BASE_URL}"
        "dicionario_de_dados_agregados_por_setores_censitarios_20260520.xlsx"
    ),
    "dicionario_de_dados_renda_responsavel_20260508.xlsx": (
        f"{IBGE_CENSO_2022_RENDA_BASE_URL}dicionario_de_dados_renda_responsavel_20260508.xlsx"
    ),
}

COL_POP_MALHA = "V0001"
COL_DOMICILIOS_MALHA = "V0002"
COL_DOMICILIOS_OCUP_MALHA = "V0007"

COL_POP_DEMOGRAFIA = "V01006"
COLS_IDADE_0_14 = ("V01031", "V01032", "V01033")
COLS_IDADE_60_MAIS = ("V01040", "V01041")

COL_RESP_DPPO = "V06001"
COL_MORADORES_DPPO = "V06002"
COL_RENDA_MEDIA_RESP = "V06004"

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
OVERPASS_FALLBACK_URLS = (
    "https://overpass-api.de/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)
OSM_SNAPSHOT: str = "2026-11-03T00:00:00Z"
OSM_ESPACOS_RAW_FILENAME = "osm_espacos_raw.json"

AREA_MINIMA_M2 = 500.0
BUFFER_BBOX_M = 1500.0
LIMIARES_DISTANCIA_M = (400.0, 800.0)
LIMIARES_ESCADA_DISTANCIA_M = (400.0, 800.0, 1000.0, 1500.0, 2000.0, 3000.0, 4000.0)
FAIXAS_DISTANCIA_ROTULOS = ("Até 400 m", "400–800 m", "Acima de 800 m")
BUFFER_EQUIPAMENTOS_M = 15.0
LIMIAR_BAIRRO_EXTREMO_PCT = 90.0
LIMIAR_BAIRRO_ALTO_PCT = 80.0
N_SETORES_DIAGNOSTICO = 20
N_BAIRROS_DESTAQUE_RANKING = 10
N_QUINTIS_RENDA = 5

# Classes de porte dos espaços (convenções do trabalho)
PORTES_ESPACOS_M2 = {
    "Local": (500.0, 2500.0),
    "de Bairro": (2500.0, 10000.0),
    "Parque": (10000.0, float("inf")),
}

OSM_TAGS_LEISURE = ("park", "garden", "nature_reserve", "recreation_ground")
OSM_TAGS_PLACE = ("square",)
OSM_TAGS_MANTIDAS = ("leisure=park", "leisure=recreation_ground", "place=square")
OSM_TAGS_FORA_CONJUNTO = ("leisure=garden", "leisure=nature_reserve")
OSM_TAGS_ALTERNATIVAS_PRACA = ("landuse=recreation_ground", "highway=pedestrian")
OSM_ACCESS_EXCLUIR = ("private", "no")
OSM_DIAGNOSTICO_NOMES_RAW_FILENAME = "osm_diagnostico_nomes_raw.json"
OSM_EQUIPAMENTOS_RAW_FILENAME = "osm_equipamentos_raw.json"

CATEGORIAS_EQUIPAMENTOS = ("infantil", "esporte", "permanencia", "iluminacao")
OSM_EQUIPAMENTOS_LEISURE = ("playground", "pitch", "fitness_station")
OSM_EQUIPAMENTOS_LEISURE_POLIGONO = ("playground", "pitch")
OSM_EQUIPAMENTOS_TAG_PERMANENCIA = ("amenity", "bench")
OSM_EQUIPAMENTOS_TAG_ILUMINACAO = ("lit", "yes")
OSM_EQUIPAMENTOS_TAG_EXCLUIR_ILUMINACAO = "highway"

OSM_EQUIPAMENTOS_CATEGORIAS = {
    "infantil": [("leisure", "playground")],
    "esporte": [("leisure", "pitch"), ("leisure", "fitness_station")],
    "permanencia": [OSM_EQUIPAMENTOS_TAG_PERMANENCIA],
    "iluminacao": [OSM_EQUIPAMENTOS_TAG_ILUMINACAO],
}

_LEISURE_EQUIP_REGEX = "|".join(OSM_EQUIPAMENTOS_LEISURE)
_CHAVE_PERM, _VALOR_PERM = OSM_EQUIPAMENTOS_TAG_PERMANENCIA
_CHAVE_ILUM, _VALOR_ILUM = OSM_EQUIPAMENTOS_TAG_ILUMINACAO
_EXCLUIR_ILUM = OSM_EQUIPAMENTOS_TAG_EXCLUIR_ILUMINACAO
OSM_EQUIPAMENTOS_QUERY_OVERPASS = (
    '[out:json][timeout:300][date:"{snapshot}"];\n'
    "(\n"
    f'  nwr["leisure"~"^({_LEISURE_EQUIP_REGEX})$"]({{bbox}});\n'
    f'  nwr["{_CHAVE_PERM}"="{_VALOR_PERM}"]({{bbox}});\n'
    f'  nwr["{_CHAVE_ILUM}"="{_VALOR_ILUM}"][!"{_EXCLUIR_ILUM}"]({{bbox}});\n'
    ");\n"
    "out geom;\n"
)

COLS_PRESENCA_EQUIPAMENTOS = {
    "infantil": "tem_infantil",
    "esporte": "tem_esporte",
    "permanencia": "tem_permanencia",
    "iluminacao": "tem_iluminacao",
}
COLS_CONTAGEM_EQUIPAMENTOS = {
    "infantil": "n_infantil",
    "esporte": "n_esporte",
    "permanencia": "n_permanencia",
    "iluminacao": "n_iluminacao",
}
COL_SCORE_ESTRUTURA = "score_estrutura"

CENARIOS_ESTRUTURA_CORTES = {
    "A": 0,
    "B": 1,
    "C": 2,
}
CENARIOS_ESTRUTURA_NOMES = {
    "A": "Todos os espaços mapeados",
    "B": "Ao menos 1 tipo de equipamento mapeado",
    "C": "2 ou mais tipos de equipamento mapeado",
}
COL_DIST_CENARIO_B = "dist_min_m_B"
COL_DIST_CENARIO_C = "dist_min_m_C"
COL_FAIXA_CENARIO_B = "faixa_distancia_B"
COL_FAIXA_CENARIO_C = "faixa_distancia_C"

FIG_LARGURA_COLUNA_IN = 6.5
FIG_LARGURA_TOTAL_IN = 9.0
FIG_DPI = 300
FONT_FAMILIES_SERIF = ["TeX Gyre Pagella", "P052", "STIXGeneral"]
COR_CINZA_ESCURO = "#333333"
COR_CINZA_MEDIO = "#707070"
COR_CINZA_BASE = "#555555"
COR_CINZA_CLARO = "#E2E2E2"
COR_DESTAQUE = "#8C2D19"
COR_BARRA_LIMIAR = "#2B5C8F"
COR_DEMAIS_SETORES_URBANOS = "#E69F00"
COR_AMBAR_TEXTO = "#8A5A00"
COR_LARANJA_TEXTO = "#C35600"
RAMPA_DISTANCIA = ("#2E7D32", "#81C784", "#D95F02")
RAMPA_FAIXAS_DISTANCIA = ("#F3D9C9", "#D98F6B", "#8C2D19")
COR_HEATMAP_EQUIP_MIN = "#E6F2EA"
COR_HEATMAP_EQUIP_MAX = "#1B5E3A"
FRACAO_DIAMETRO_MAX_CIRCULO_MAPA = 0.03
LIMIAR_BASE_PEQUENA_PCT = 5.0

# Exportação WebGIS (convenções do trabalho)
TOLERANCIA_SIMPLIFICACAO_LIMITE_M = 25.0
TOLERANCIA_SIMPLIFICACAO_FCU_M = 8.0
TOLERANCIA_SIMPLIFICACAO_ESPACOS_M = 2.0
CASAS_DECIMAIS_COORDENADAS = 5
CASAS_DECIMAIS_DISTANCIA_M = 1

