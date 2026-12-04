"""Testes sintéticos do módulo de seleção e cópia de figuras do site."""

import hashlib
import json
from pathlib import Path

import pytest

from greenaccess_jp import config, figuras_site


def _preparar_origem(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registro: dict[str, dict[str, str]],
    arquivos: dict[str, bytes],
) -> tuple[Path, Path]:
    origem = tmp_path / "origem"
    destino = tmp_path / "docs" / "figures"
    origem.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "DOCS_FIGURES_DIR", destino)
    (origem / "figuras.json").write_text(
        json.dumps(registro, ensure_ascii=False),
        encoding="utf-8",
    )
    for nome, conteudo in arquivos.items():
        (origem / nome).write_bytes(conteudo)
    return origem, destino


def test_copia_bytes_identicos_e_metadados(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bytes_a = b"\x89PNG\r\n\x1a\nconteudo-figura-a"
    bytes_b = b"\x89PNG\r\n\x1a\nconteudo-figura-b"
    registro = {
        "fig_a": {
            "nome": "fig_a",
            "png": "fig_a.png",
            "titulo": "Mapa A",
            "legenda": "Legenda A",
            "alt": "Texto alternativo A",
        },
        "fig_b": {
            "nome": "fig_b",
            "png": "fig_b.png",
            "titulo": "Grafico B",
            "legenda": "Legenda B",
            "alt": "Texto alternativo B",
        },
    }
    origem, destino = _preparar_origem(
        tmp_path,
        monkeypatch,
        registro,
        {"fig_a.png": bytes_a, "fig_b.png": bytes_b},
    )

    saida = figuras_site.copiar_figuras_site(
        origem,
        destino,
        arquivo_sintese="fig_a.png",
    )

    assert len(saida) == 2
    assert set(saida[0].keys()) == {"arquivo", "titulo", "legenda", "alt", "sintese"}
    assert [item["sintese"] for item in saida] == [True, False]
    assert not (destino / "figuras.json").exists()

    for nome, original in (("fig_a.png", bytes_a), ("fig_b.png", bytes_b)):
        copiado = (destino / nome).read_bytes()
        assert copiado == original
        assert hashlib.sha256(copiado).hexdigest() == hashlib.sha256(original).hexdigest()


def test_svg_na_origem_nao_e_copiado(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registro = {
        "fig_a": {
            "nome": "fig_a",
            "png": "fig_a.png",
            "svg": "fig_a.svg",
            "titulo": "Mapa A",
            "legenda": "Legenda A",
            "alt": "Texto alternativo A",
        }
    }
    origem, destino = _preparar_origem(
        tmp_path,
        monkeypatch,
        registro,
        {
            "fig_a.png": b"\x89PNG\r\n\x1a\npng",
            "fig_a.svg": b"<svg></svg>",
            "extra.svg": b"<svg></svg>",
        },
    )

    figuras_site.copiar_figuras_site(origem, destino, arquivo_sintese="fig_a.png")

    arquivos_destino = sorted(p.name for p in destino.iterdir())
    assert arquivos_destino == ["fig_a.png"]


def test_erro_sem_texto_alternativo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registro = {
        "fig_a": {
            "nome": "fig_a",
            "png": "fig_a.png",
            "titulo": "Mapa A",
            "legenda": "Legenda A",
            "alt": "   ",
        }
    }
    origem, destino = _preparar_origem(
        tmp_path,
        monkeypatch,
        registro,
        {"fig_a.png": b"\x89PNG\r\n\x1a\npng"},
    )

    with pytest.raises(ValueError, match="alt"):
        figuras_site.copiar_figuras_site(origem, destino, arquivo_sintese="fig_a.png")


def test_erro_sintese_nao_registrada(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registro = {
        "fig_a": {
            "nome": "fig_a",
            "png": "fig_a.png",
            "titulo": "Mapa A",
            "legenda": "Legenda A",
            "alt": "Texto alternativo A",
        }
    }
    origem, destino = _preparar_origem(
        tmp_path,
        monkeypatch,
        registro,
        {"fig_a.png": b"\x89PNG\r\n\x1a\npng"},
    )

    with pytest.raises(ValueError, match="síntese"):
        figuras_site.copiar_figuras_site(origem, destino, arquivo_sintese="outra.png")
    assert not destino.exists()


def test_erro_png_ausente(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registro = {
        "fig_a": {
            "nome": "fig_a",
            "png": "fig_a.png",
            "titulo": "Mapa A",
            "legenda": "Legenda A",
            "alt": "Texto alternativo A",
        }
    }
    origem, destino = _preparar_origem(tmp_path, monkeypatch, registro, {})

    with pytest.raises(FileNotFoundError, match="ausente"):
        figuras_site.copiar_figuras_site(origem, destino, arquivo_sintese="fig_a.png")


def test_erro_nome_com_barra_e_destino_fora(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registro = {
        "fig_a": {
            "nome": "fig_a",
            "png": "sub/fig_a.png",
            "titulo": "Mapa A",
            "legenda": "Legenda A",
            "alt": "Texto alternativo A",
        }
    }
    origem, destino = _preparar_origem(tmp_path, monkeypatch, registro, {})

    with pytest.raises(ValueError, match="barra"):
        figuras_site.copiar_figuras_site(origem, destino, arquivo_sintese="fig_a.png")

    with pytest.raises(ValueError, match="barra"):
        figuras_site.copiar_figuras_site(origem, destino, arquivo_sintese="/tmp/fig_a.png")

    fora = tmp_path / "fora"
    with pytest.raises(ValueError, match="fora da pasta de figuras"):
        figuras_site.copiar_figuras_site(origem, fora, arquivo_sintese="fig_a.png")
