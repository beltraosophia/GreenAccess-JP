"""Seleção e cópia verificada de figuras PNG para a pasta pública do site."""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from greenaccess_jp import config

_NOME_REGISTRO = "figuras.json"
_CAMPOS_TEXTO = ("titulo", "legenda", "alt")


def _validar_pasta_destino(pasta_destino: Path | str) -> Path:
    destino = config.resolver_caminho(pasta_destino).resolve()
    base = config.DOCS_FIGURES_DIR.resolve()
    if not destino.is_relative_to(base):
        raise ValueError(f"Destino fora da pasta de figuras do site recusado: {pasta_destino}.")
    return destino


def _validar_nome_arquivo(nome: Any, rotulo: str) -> str:
    if not isinstance(nome, str) or not nome.strip():
        raise ValueError(f"Nome de arquivo ausente ou vazio em '{rotulo}'.")
    if nome != nome.strip():
        raise ValueError(
            f"Nome de arquivo com espaços nas extremidades em '{rotulo}': '{nome}'."
        )
    if (
        "/" in nome
        or "\\" in nome
        or Path(nome).is_absolute()
        or nome in {".", ".."}
        or Path(nome).name != nome
    ):
        raise ValueError(
            f"Nome de arquivo inválido em '{rotulo}': não pode conter barra nem caminho absoluto."
        )
    if not nome.lower().endswith(".png"):
        raise ValueError(f"Apenas arquivos PNG são aceitos em '{rotulo}': '{nome}'.")
    return nome


def _sha256_arquivo(caminho: Path) -> str:
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


def copiar_figuras_site(
    pasta_origem: Path | str = config.REPORTS_FIGURES_DIR,
    pasta_destino: Path | str = config.DOCS_FIGURES_DIR,
    *,
    arquivo_sintese: str,
) -> list[dict[str, Any]]:
    """Copia os PNG registrados para o site, confere SHA-256 e devolve os metadados."""
    origem = config.resolver_caminho(pasta_origem).resolve()
    destino = _validar_pasta_destino(pasta_destino)
    sintese = _validar_nome_arquivo(arquivo_sintese, "arquivo_sintese")

    caminho_registro = origem / _NOME_REGISTRO
    if not caminho_registro.is_file():
        raise FileNotFoundError(
            f"Registro de figuras ausente: {config.caminho_relativo(caminho_registro)}."
        )

    registro = json.loads(caminho_registro.read_text(encoding="utf-8"))
    if not isinstance(registro, Mapping) or len(registro) == 0:
        raise ValueError("Registro de figuras vazio ou em formato inválido.")

    # Valida todas as entradas antes de escrever para evitar cópia parcial em caso de erro.
    plano_copia: list[tuple[Path, Path, dict[str, Any]]] = []
    nomes_vistos: set[str] = set()

    for chave, entrada in registro.items():
        if not isinstance(entrada, Mapping):
            raise ValueError(f"Entrada inválida no registro de figuras para '{chave}'.")

        nome_png = _validar_nome_arquivo(entrada.get("png"), f"png ({chave})")
        if nome_png in nomes_vistos:
            raise ValueError(f"Arquivo PNG duplicado no registro de figuras: '{nome_png}'.")
        nomes_vistos.add(nome_png)

        textos: dict[str, str] = {}
        for campo in _CAMPOS_TEXTO:
            valor = entrada.get(campo)
            if not isinstance(valor, str) or not valor.strip():
                raise ValueError(f"Campo '{campo}' vazio ou ausente para '{chave}'.")
            textos[campo] = valor.strip()

        arq_origem = (origem / nome_png).resolve()
        if arq_origem.parent != origem or not arq_origem.is_relative_to(origem):
            raise ValueError(f"Caminho de origem inválido para '{nome_png}'.")
        if not arq_origem.is_file():
            raise FileNotFoundError(f"PNG registrado ausente na origem: '{nome_png}'.")

        arq_destino = (destino / nome_png).resolve()
        if arq_destino.parent != destino or not arq_destino.is_relative_to(destino):
            raise ValueError(f"Destino fora da pasta de figuras do site: '{nome_png}'.")

        plano_copia.append(
            (
                arq_origem,
                arq_destino,
                {
                    "arquivo": nome_png,
                    "titulo": textos["titulo"],
                    "legenda": textos["legenda"],
                    "alt": textos["alt"],
                    "sintese": nome_png == sintese,
                },
            )
        )

    if sintese not in nomes_vistos:
        raise ValueError(f"Figura-síntese não registrada no arquivo de metadados: '{sintese}'.")

    destino.mkdir(parents=True, exist_ok=True)
    metadados: list[dict[str, Any]] = []
    for arq_origem, arq_destino, item in plano_copia:
        dados = arq_origem.read_bytes()
        hash_origem = hashlib.sha256(dados).hexdigest()
        arq_destino.write_bytes(dados)
        hash_destino = _sha256_arquivo(arq_destino)
        if hash_origem != hash_destino:
            raise ValueError(f"Divergência de SHA-256 ao copiar '{item['arquivo']}'.")
        metadados.append(item)

    return metadados
