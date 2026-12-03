"""Testes mínimos de configuração e estrutura inicial do pacote greenaccess_jp."""

import greenaccess_jp
from greenaccess_jp import config


def test_package_version() -> None:
    assert greenaccess_jp.__version__ == "0.1.0"


def test_config_constantes_metodologicas() -> None:
    assert config.CRS_METRICO == "EPSG:31985"
    assert config.CRS_WEB == "EPSG:4326"
    assert config.CD_MUN_JP == "2507507"
    assert config.AREA_MINIMA_M2 == 500.0
    assert config.BUFFER_BBOX_M == 1500.0
    assert config.LIMIARES_DISTANCIA_M == (400.0, 800.0)
    assert config.BUFFER_EQUIPAMENTOS_M == 15.0


def test_osm_snapshot_fixado_utc() -> None:
    assert isinstance(config.OSM_SNAPSHOT, str)
    assert config.OSM_SNAPSHOT == "2026-11-03T00:00:00Z"
