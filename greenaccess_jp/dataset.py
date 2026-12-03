"""Funções de download, verificação de cache e atualização do manifesto (IBGE e Overpass)."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import requests

from greenaccess_jp import config

if TYPE_CHECKING:
    import geopandas as gpd


def listar_diretorio_http(url: str, timeout: int = 60) -> list[str]:
    """Lista os nomes de arquivos e subdiretórios presentes em uma página de índice HTTP/FTP."""
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    hrefs = re.findall(r'href="([^"?][^"]*)"', resp.text)
    return [
        h
        for h in hrefs
        if not h.startswith("/") and not h.startswith("http") and h not in ("../",)
    ]


def calcular_sha256(caminho: Path, chunk_size: int = 1024 * 1024) -> str:
    hasher = hashlib.sha256()
    with caminho.open("rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def carregar_manifesto(manifest_path: Path = config.MANIFEST_PATH) -> dict[str, Any]:
    """Carrega o arquivo manifest.json de downloads brutos ou retorna estrutura vazia."""
    if not manifest_path.exists():
        return {"arquivos": {}}
    with manifest_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if "arquivos" not in data or not isinstance(data["arquivos"], dict):
        data["arquivos"] = {}
    return data


def salvar_manifesto(
    manifesto: dict[str, Any], manifest_path: Path = config.MANIFEST_PATH
) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifesto, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")


def cache_valido(
    destino: Path | str,
    url: str,
    manifest_path: Path = config.MANIFEST_PATH,
    metadados_obrigatorios: dict[str, Any] | None = None,
) -> bool:
    """Verifica se o arquivo local existe e confere com URL, tamanho, sha256 e metadados."""
    destino_abs = config.resolver_caminho(destino)
    if not destino_abs.exists():
        return False
    manifesto = carregar_manifesto(manifest_path)
    registro = manifesto.get("arquivos", {}).get(destino_abs.name)
    if not registro:
        return False
    if registro.get("url") != url:
        return False
    if registro.get("tamanho_bytes") != destino_abs.stat().st_size:
        return False
    if metadados_obrigatorios:
        for chave, valor in metadados_obrigatorios.items():
            if registro.get(chave) != valor:
                return False
    sha_atual = calcular_sha256(destino_abs)
    return registro.get("sha256") == sha_atual


def baixar_arquivo(
    url: str,
    destino: Path | str,
    manifest_path: Path = config.MANIFEST_PATH,
    forcar: bool = False,
    metadados_extras: dict[str, Any] | None = None,
    timeout: int = 300,
) -> Path:
    """Baixa um arquivo se não estiver em cache válido e atualiza o manifest.json."""
    destino_abs = config.resolver_caminho(destino)
    destino_abs.parent.mkdir(parents=True, exist_ok=True)
    caminho_rel = Path(config.caminho_relativo(destino_abs))

    if not forcar and cache_valido(
        destino=destino_abs,
        url=url,
        manifest_path=manifest_path,
        metadados_obrigatorios=metadados_extras,
    ):
        return caminho_rel

    temp_path = destino_abs.with_suffix(destino_abs.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with temp_path.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    temp_path.replace(destino_abs)

    sha256 = calcular_sha256(destino_abs)
    tamanho = destino_abs.stat().st_size
    agora_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    manifesto = carregar_manifesto(manifest_path)
    registro: dict[str, Any] = {
        "nome_arquivo": destino_abs.name,
        "caminho": caminho_rel.as_posix(),
        "url": url,
        "data_hora_utc": agora_utc,
        "tamanho_bytes": tamanho,
        "sha256": sha256,
    }
    if metadados_extras:
        registro.update(metadados_extras)

    manifesto["arquivos"][destino_abs.name] = registro
    salvar_manifesto(manifesto, manifest_path)
    return caminho_rel


def garantir_dicionarios_ibge(references_dir: Path = config.REFERENCES_DIR) -> dict[str, Path]:
    """Garante que os dicionários de dados do IBGE estejam salvos em references/."""
    references_dir.mkdir(parents=True, exist_ok=True)
    caminhos: dict[str, Path] = {}
    for nome, url in config.IBGE_DICIONARIOS_URLS.items():
        destino = references_dir / nome
        if not destino.exists():
            resp = requests.get(url, timeout=120)
            resp.raise_for_status()
            destino.write_bytes(resp.content)
        caminhos[nome] = Path(config.caminho_relativo(destino))
    return caminhos


def garantir_dados_censo_brutos(
    raw_dir: Path = config.RAW_DIR,
    manifest_path: Path = config.MANIFEST_PATH,
    forcar: bool = False,
) -> dict[str, Path]:
    """Baixa (ou reutiliza do cache validado por sha256) os insumos do Censo 2022."""
    malha_path = baixar_arquivo(
        url=config.IBGE_MALHA_PB_URL,
        destino=raw_dir / config.IBGE_MALHA_PB_FILENAME,
        manifest_path=manifest_path,
        forcar=forcar,
    )
    demografia_path = baixar_arquivo(
        url=config.IBGE_DEMOGRAFIA_ZIP_URL,
        destino=raw_dir / config.IBGE_DEMOGRAFIA_ZIP_FILENAME,
        manifest_path=manifest_path,
        forcar=forcar,
    )
    renda_path = baixar_arquivo(
        url=config.IBGE_RENDA_ZIP_URL,
        destino=raw_dir / config.IBGE_RENDA_ZIP_FILENAME,
        manifest_path=manifest_path,
        forcar=forcar,
    )
    return {
        "malha_gpkg": malha_path,
        "demografia_zip": demografia_path,
        "renda_zip": renda_path,
    }


def consultar_overpass_cache(
    query: str,
    snapshot: str,
    destino: Path | str,
    bbox: tuple[float, float, float, float] | None = None,
    manifest_path: Path = config.MANIFEST_PATH,
    forcar: bool = False,
    timeout: int = 300,
) -> Path:
    """Executa consulta na Overpass API (ou reutiliza cache por query + snapshot + sha256)."""
    destino_abs = config.resolver_caminho(destino)
    destino_abs.parent.mkdir(parents=True, exist_ok=True)
    caminho_rel = Path(config.caminho_relativo(destino_abs))

    if not forcar and destino_abs.exists():
        manifesto = carregar_manifesto(manifest_path)
        reg = manifesto.get("arquivos", {}).get(destino_abs.name)
        if (
            reg
            and reg.get("snapshot") == snapshot
            and reg.get("query") == query
            and reg.get("tamanho_bytes") == destino_abs.stat().st_size
            and reg.get("sha256") == calcular_sha256(destino_abs)
        ):
            return caminho_rel

    ultimo_erro: Exception | None = None
    url_usada: str | None = None
    conteudo_bytes: bytes | None = None

    for endpoint in config.OVERPASS_FALLBACK_URLS:
        try:
            resp = requests.post(
                endpoint,
                data={"data": query},
                timeout=timeout,
                headers={"User-Agent": "GreenAccess-JP/0.1 (pesquisa academica)"},
            )
            resp.raise_for_status()
            dados_json = resp.json()
            if "elements" not in dados_json:
                raise ValueError(f"Resposta Overpass sem chave 'elements' em {endpoint}")
            conteudo_bytes = resp.content
            url_usada = endpoint
            break
        except Exception as exc:
            ultimo_erro = exc

    if conteudo_bytes is None or url_usada is None:
        raise RuntimeError(f"Falha ao consultar Overpass API: {ultimo_erro}") from ultimo_erro

    temp_path = destino_abs.with_suffix(destino_abs.suffix + ".part")
    temp_path.write_bytes(conteudo_bytes)
    temp_path.replace(destino_abs)

    sha256 = calcular_sha256(destino_abs)
    tamanho = destino_abs.stat().st_size
    agora_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    manifesto = carregar_manifesto(manifest_path)
    registro: dict[str, Any] = {
        "nome_arquivo": destino_abs.name,
        "caminho": caminho_rel.as_posix(),
        "url": url_usada,
        "data_hora_utc": agora_utc,
        "tamanho_bytes": tamanho,
        "sha256": sha256,
        "snapshot": snapshot,
        "query": query,
    }
    if bbox is not None:
        registro["bbox_sul_oeste_norte_leste"] = list(bbox)

    manifesto["arquivos"][destino_abs.name] = registro
    salvar_manifesto(manifesto, manifest_path)
    return caminho_rel


def montar_query_equipamentos_overpass(
    bbox: tuple[float, float, float, float],
    snapshot: str = config.OSM_SNAPSHOT,
) -> str:
    """Monta a consulta Overpass QL dos equipamentos com snapshot fixo e bbox WGS84."""
    sul, oeste, norte, leste = bbox
    bbox_str = f"{sul},{oeste},{norte},{leste}"
    return config.OSM_EQUIPAMENTOS_QUERY_OVERPASS.format(
        snapshot=snapshot,
        bbox=bbox_str,
    )


def baixar_equipamentos_osm_brutos(
    gdf_setores_31985: gpd.GeoDataFrame,
    snapshot: str = config.OSM_SNAPSHOT,
    destino: Path | str = config.RAW_DIR / config.OSM_EQUIPAMENTOS_RAW_FILENAME,
    manifest_path: Path = config.MANIFEST_PATH,
    forcar: bool = False,
) -> tuple[Path, tuple[float, float, float, float], str]:
    """Baixa ou reutiliza do cache os equipamentos do OpenStreetMap com registro no manifesto.

    Retorna ``(caminho_relativo, bbox_wgs84, query)``, com ``bbox_wgs84`` em graus WGS84
    ``(sul, oeste, norte, leste)``. Levanta RuntimeError se todos os endpoints falharem.
    """
    from greenaccess_jp.osm import calcular_bbox_consulta_wgs84

    bbox = calcular_bbox_consulta_wgs84(gdf_setores_31985, buffer_m=config.BUFFER_BBOX_M)
    query = montar_query_equipamentos_overpass(bbox=bbox, snapshot=snapshot)
    caminho_rel = consultar_overpass_cache(
        query=query,
        snapshot=snapshot,
        destino=destino,
        bbox=bbox,
        manifest_path=manifest_path,
        forcar=forcar,
    )
    return caminho_rel, bbox, query
