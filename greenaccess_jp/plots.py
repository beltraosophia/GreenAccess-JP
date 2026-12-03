"""Configuração visual Tufte e funções auxiliares para gráficos e exportação de figuras."""

from __future__ import annotations

import json
import math
import re
import textwrap
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.transforms import blended_transform_factory, offset_copy

from greenaccess_jp import config, proximidade

_FONTES_SISTEMA_CANDIDATAS = (
    Path("/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyrepagella-regular.otf"),
    Path("/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyrepagella-italic.otf"),
)


def _registrar_fontes_sistema() -> None:
    for caminho_otf in _FONTES_SISTEMA_CANDIDATAS:
        if caminho_otf.exists():
            fm.fontManager.addfont(str(caminho_otf))


def aplicar_estilo_tufte() -> None:
    """Configura o Matplotlib segundo o padrão Tufte (sem negrito; hierarquia por corpo/itálico)."""
    _registrar_fontes_sistema()
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": config.FONT_FAMILIES_SERIF,
            "font.weight": "normal",
            "font.size": 9.5,
            "axes.titlesize": 11.0,
            "axes.titleweight": "normal",
            "figure.titlesize": 11.0,
            "figure.titleweight": "normal",
            "axes.labelsize": 9.0,
            "axes.labelweight": "normal",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.6,
            "axes.grid": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 9.0,
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": config.FIG_DPI,
            "svg.fonttype": "none",
        }
    )


def _fmt_int(valor: int | float) -> str:
    return f"{int(round(valor)):,}".replace(",", ".")


def _fmt_pct(valor: float, casas: int = 1) -> str:
    return f"{valor:.{casas}f}%".replace(".", ",")


def aplicar_range_frame(
    ax: Axes,
    x_bounds: tuple[float, float] | None = None,
    y_bounds: tuple[float, float] | None = None,
    offset_pts: float = 4.0,
) -> None:
    """Oculta bordas superior/direita e limita as linhas dos eixos ao intervalo dos dados."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if x_bounds is not None:
        ax.spines["bottom"].set_bounds(x_bounds[0], x_bounds[1])
        ax.spines["bottom"].set_position(("outward", offset_pts))
    else:
        ax.spines["bottom"].set_visible(False)

    if y_bounds is not None:
        ax.spines["left"].set_bounds(y_bounds[0], y_bounds[1])
        ax.spines["left"].set_position(("outward", offset_pts))
    else:
        ax.spines["left"].set_visible(False)


def verificar_texto_figura(fig: Figure) -> None:
    """Valida requisitos de layout da figura (limites, sobreposição, corpo, peso e códigos)."""
    if fig.canvas is None:
        FigureCanvasAgg(fig)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bbox_fig = fig.bbox

    todos_textos = [
        t
        for t in fig.findobj(mpl.text.Text)
        if t.get_visible() and t.get_text().strip() != ""
    ]
    if not todos_textos:
        return

    if fig.texts:
        rodape = min(fig.texts, key=lambda t: t.get_window_extent(renderer=renderer).y0)
    else:
        rodape = min(todos_textos, key=lambda t: t.get_window_extent(renderer=renderer).y0)

    bboxes_textos: list[tuple[str, Any]] = []

    for t in todos_textos:
        txt = t.get_text()

        tamanho_pt = float(t.get_fontsize())
        if tamanho_pt < 8.0 - 1e-6:
            raise ValueError(f"Texto com corpo menor que 8 pt ({tamanho_pt:.1f} pt): '{txt}'")

        peso = str(t.get_fontweight()).lower()
        if peso not in ("normal", "regular", "400"):
            raise ValueError(f"Texto em negrito ou peso não permitido ({peso}): '{txt}'")

        if "EPSG" in txt.upper():
            raise ValueError(f"Menção a 'EPSG' encontrada no texto da figura: '{txt}'")

        if t is not rodape and config.COL_POP_MALHA in txt:
            raise ValueError(
                f"Código de variável '{config.COL_POP_MALHA}' fora do rodapé: '{txt}'"
            )

        bb = t.get_window_extent(renderer=renderer)

        if (
            bb.x0 < bbox_fig.x0 - 1e-4
            or bb.y0 < bbox_fig.y0 - 1e-4
            or bb.x1 > bbox_fig.x1 + 1e-4
            or bb.y1 > bbox_fig.y1 + 1e-4
        ):
            raise ValueError(f"Texto fora dos limites da figura: '{txt}'")

        bboxes_textos.append((txt, bb))

    for i in range(len(bboxes_textos)):
        for j in range(i + 1, len(bboxes_textos)):
            txt_i, bb_i = bboxes_textos[i]
            txt_j, bb_j = bboxes_textos[j]
            if bb_i.overlaps(bb_j):
                raise ValueError(f"Sobreposição entre caixas de texto: '{txt_i}' e '{txt_j}'")


def salvar(
    fig: Figure,
    nome: str,
    titulo: str,
    legenda: str,
    alt: str,
    figures_dir: Path = config.REPORTS_FIGURES_DIR,
    figuras_json_path: Path = config.FIGURAS_JSON_PATH,
) -> dict[str, str]:
    """Exporta a figura no tamanho exato em SVG e PNG (300 dpi) e atualiza figuras.json."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    figuras_json_path.parent.mkdir(parents=True, exist_ok=True)

    stem = nome.removesuffix(".svg").removesuffix(".png")
    svg_path = figures_dir / f"{stem}.svg"
    png_path = figures_dir / f"{stem}.png"

    fig.savefig(svg_path, format="svg")
    fig.savefig(png_path, format="png", dpi=config.FIG_DPI)
    plt.close(fig)

    dados_figuras: dict[str, Any] = {}
    if figuras_json_path.exists():
        with figuras_json_path.open("r", encoding="utf-8") as f:
            dados_figuras = json.load(f)

    registro = {
        "nome": stem,
        "titulo": titulo,
        "legenda": legenda,
        "alt": alt,
        "svg": f"{stem}.svg",
        "png": f"{stem}.png",
    }
    dados_figuras[stem] = registro

    with figuras_json_path.open("w", encoding="utf-8") as f:
        json.dump(dados_figuras, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")

    return {
        "svg": config.caminho_relativo(svg_path),
        "png": config.caminho_relativo(png_path),
    }


def plotar_cobertura_dados_1_0(gdf_urb: gpd.GeoDataFrame) -> tuple[Figure, str]:
    """Cleveland dot plot da cobertura por variável nos setores com moradores."""
    aplicar_estilo_tufte()

    df_hab = gdf_urb.loc[~gdf_urb["sem_moradores"]]
    n_hab = len(df_hab)
    pop_hab = int(df_hab["pop_total"].sum())

    variaveis_cfg = [
        ("Renda do responsável", df_hab["sigilo_renda"]),
        ("Idade de 0 a 14 anos", df_hab["sigilo_0_14"]),
        ("Idade de 60 anos ou mais", df_hab["sigilo_60_mais"]),
    ]

    metricas_brutas = []
    for rotulo, flag in variaveis_cfg:
        n_sem = int(flag.sum())
        pct_set = 100.0 * n_sem / n_hab
        pop_sem = int(df_hab.loc[flag, "pop_total"].sum())
        pct_pop = 100.0 * pop_sem / pop_hab
        metricas_brutas.append((rotulo, n_sem, pct_set, pop_sem, pct_pop))

    metricas_brutas.sort(key=lambda item: item[2], reverse=True)
    n_linhas = len(metricas_brutas)
    metricas = [
        (rotulo, float(n_linhas - 1 - idx), n_sem, pct_set, pop_sem, pct_pop)
        for idx, (rotulo, n_sem, pct_set, pop_sem, pct_pop) in enumerate(metricas_brutas)
    ]

    max_pct_set = max(m[3] for m in metricas)
    max_pct_pop = max(m[5] for m in metricas)

    titulo = (
        f"O sigilo atinge até {_fmt_pct(max_pct_set)} dos setores, "
        f"mas no máximo {_fmt_pct(max_pct_pop)} dos moradores"
    )

    fig, ax = plt.subplots(figsize=(config.FIG_LARGURA_COLUNA_IN, 3.2))
    fig.subplots_adjust(left=0.29, right=0.95, top=0.72, bottom=0.25)

    for idx, (_, y_pos, _, pct_set, _, pct_pop) in enumerate(metricas):
        ax.plot(
            [pct_pop, pct_set],
            [y_pos, y_pos],
            color="#999999",
            linewidth=0.7,
            zorder=1,
        )
        ax.scatter(
            [pct_pop],
            [y_pos],
            s=28,
            facecolor=config.COR_DESTAQUE,
            edgecolor=config.COR_DESTAQUE,
            linewidth=0.8,
            zorder=3,
        )
        ax.scatter(
            [pct_set],
            [y_pos],
            s=28,
            facecolor="white",
            edgecolor=config.COR_CINZA_BASE,
            linewidth=0.8,
            zorder=3,
        )

        ax.text(
            pct_pop - 0.14,
            y_pos,
            _fmt_pct(pct_pop),
            ha="right",
            va="center",
            fontsize=8.5,
            color=config.COR_DESTAQUE,
        )
        ax.text(
            pct_set + 0.14,
            y_pos,
            _fmt_pct(pct_set),
            ha="left",
            va="center",
            fontsize=8.5,
            color="#222222",
        )
        if idx == 0:
            ax.text(
                pct_pop,
                y_pos + 0.17,
                "moradores",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=config.COR_DESTAQUE,
            )
            ax.text(
                pct_set,
                y_pos + 0.17,
                "setores",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#222222",
            )

    ax.set_yticks([m[1] for m in metricas])
    ax.set_yticklabels([m[0] for m in metricas], fontsize=9.0)
    ax.tick_params(axis="y", length=0, pad=8)

    ax.set_xlim(-0.55, max_pct_set + 0.95)
    ax.set_ylim(-0.45, 2.55)
    ax.set_xticks([0, 2, 4, 6])
    ax.set_xticklabels(["0%", "2%", "4%", "6%"], fontsize=8.5)
    aplicar_range_frame(ax, x_bounds=(0.0, max_pct_set), y_bounds=None)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.set_xlabel("Proporção sem dado por sigilo estatístico (%)", fontsize=9.0, labelpad=6)

    fig.text(0.02, 0.93, titulo, ha="left", va="top", fontsize=10.2, color="#111111")
    fig.text(
        0.02,
        0.83,
        f"Base: {_fmt_int(n_hab)} setores com moradores ({_fmt_int(pop_hab)} pessoas)",
        ha="left",
        va="top",
        fontsize=8.5,
        fontstyle="italic",
        color="#444444",
    )
    fig.text(
        0.02,
        0.03,
        (
            f"Fonte: IBGE, Censo Demográfico 2022 ({config.COL_POP_MALHA}, "
            f"V01031–33, V01040–41, {config.COL_RENDA_MEDIA_RESP})."
        ),
        ha="left",
        va="bottom",
        fontsize=8.0,
        fontstyle="italic",
        color="#555555",
    )

    return fig, titulo


_PADROES_PROIBIDOS_1_0: tuple[str, ...] = (
    r"\bcenários?\b",
    r"\bscores?\b",
    r"\bcategorias?\b",
    r"\bdéficits?\b",
    r"\bqualidades?\b",
    r"\bacessos?\b",
    r"\blacunas?\b",
    r"\bcrític[oa]s?\b",
    r"\báreas?\s+verdes?\b",
    r"\bportes?\b",
    r"\bdesatendid[oa]s?\b",
)


def _checar_vocabulario_1_0(texto: str) -> None:
    texto_min = texto.lower()
    for padrao in _PADROES_PROIBIDOS_1_0:
        if re.search(padrao, texto_min):
            raise AssertionError(f"Termo proibido pelo vocabulário no texto: '{texto}'")


def _fmt_pessoas_1_0(valor: float) -> str:
    if abs(valor - round(valor)) < 1e-9:
        return _fmt_int(int(round(valor)))
    return _fmt_dec(valor, 1)


def _eixo_boxplot_populacao_1_0(max_p95: float) -> tuple[list[int], float]:
    if max_p95 <= 0:
        raise ValueError(f"Maior percentil 95 deve ser positivo; obtido {max_p95}.")

    escala = 1
    while True:
        for base in (1, 2, 5):
            passo = base * escala
            n_passos = math.ceil(max_p95 / passo)
            if n_passos <= 6:
                teto = int(n_passos * passo)
                ticks = list(range(0, teto + 1, passo))
                return ticks, float(teto)
        escala *= 10


def resumir_populacao_setores_1_0(
    gdf_urb: gpd.GeoDataFrame | pd.DataFrame,
) -> pd.DataFrame:
    """Resume quantis da população residente por grupo nos setores urbanos com moradores."""
    obrigatorias = {"sem_moradores", "is_fcu", "pop_total"}
    faltantes = obrigatorias - set(gdf_urb.columns)
    if faltantes:
        raise ValueError(f"Colunas ausentes para o resumo populacional: {sorted(faltantes)}")

    df_hab = gdf_urb.loc[~gdf_urb["sem_moradores"]]
    if df_hab.empty:
        raise ValueError("Não há setores urbanos com moradores na tabela.")

    grupos = (
        ("Favelas e Comunidades Urbanas", df_hab["is_fcu"].astype(bool)),
        ("Demais setores urbanos", ~df_hab["is_fcu"].astype(bool)),
    )

    linhas: list[dict[str, Any]] = []
    for nome, mascara in grupos:
        vals = df_hab.loc[mascara, "pop_total"].to_numpy(dtype=float)
        if len(vals) == 0:
            raise ValueError(f"Grupo sem setores com moradores: {nome}")
        if not np.isfinite(vals).all() or (vals <= 0).any():
            raise ValueError(f"Valores de população inválidos no grupo: {nome}")

        p5, q1, med, q3, p95 = (
            float(x) for x in np.percentile(vals, [5, 25, 50, 75, 95])
        )
        linhas.append(
            {
                "grupo": nome,
                "setores": int(len(vals)),
                "mediana": med,
                "Q1": q1,
                "Q3": q3,
                "p5": p5,
                "p95": p95,
                "maior": int(round(float(vals.max()))),
            }
        )

    return pd.DataFrame(linhas)


def montar_titulo_boxplot_populacao_1_0(med_fcu: float, med_demais: float) -> str:
    """Monta o título de ação comparando as medianas populacionais dos dois grupos."""
    s_fcu = _fmt_pessoas_1_0(med_fcu)
    s_dem = _fmt_pessoas_1_0(med_demais)
    if med_fcu < med_demais:
        return (
            f"Setores em Favelas e Comunidades Urbanas têm população mediana menor: "
            f"{s_fcu} pessoas, ante {s_dem} nos demais setores urbanos"
        )
    if med_fcu > med_demais:
        return (
            f"Setores em Favelas e Comunidades Urbanas têm população mediana maior: "
            f"{s_fcu} pessoas, ante {s_dem} nos demais setores urbanos"
        )
    return (
        "Setores em Favelas e Comunidades Urbanas têm a mesma população mediana "
        f"dos demais setores urbanos: {s_fcu} pessoas"
    )


def montar_metadados_boxplot_populacao_1_0(
    df_resumo: pd.DataFrame,
    n_hab: int,
    pop_hab: int,
    titulo: str,
) -> tuple[str, str]:
    """Monta legenda e texto alternativo do boxplot de população por setor."""
    row_fcu = df_resumo.iloc[0]
    row_dem = df_resumo.iloc[1]
    _, teto_eixo = _eixo_boxplot_populacao_1_0(float(df_resumo["p95"].max()))

    legenda = (
        f"Distribuição da população residente nos {_fmt_int(n_hab)} setores censitários "
        f"urbanos com moradores ({_fmt_int(pop_hab)} pessoas), comparando Favelas e "
        f"Comunidades Urbanas ({_fmt_int(int(row_fcu['setores']))} setores) e demais "
        f"setores urbanos ({_fmt_int(int(row_dem['setores']))} setores). Cada linha "
        "representa o intervalo do percentil 5 ao percentil 95 (linha fina), o intervalo "
        "interquartil do 1º ao 3º quartil (traço mais espesso) e a mediana (ponto); o maior "
        "setor de cada grupo figura na coluna da direita."
    )
    alt = (
        "Boxplot horizontal estilo Tufte com duas linhas, em eixo de 0 a "
        f"{_fmt_int(int(teto_eixo))} pessoas, acompanhado das colunas Setores e Maior "
        "setor (pessoas). Favelas e Comunidades Urbanas "
        f"({_fmt_int(int(row_fcu['setores']))} setores): percentil 5 de "
        f"{_fmt_pessoas_1_0(float(row_fcu['p5']))}, 1º quartil de "
        f"{_fmt_pessoas_1_0(float(row_fcu['Q1']))}, mediana de "
        f"{_fmt_pessoas_1_0(float(row_fcu['mediana']))}, 3º quartil de "
        f"{_fmt_pessoas_1_0(float(row_fcu['Q3']))}, percentil 95 de "
        f"{_fmt_pessoas_1_0(float(row_fcu['p95']))} e maior setor com "
        f"{_fmt_int(int(row_fcu['maior']))} pessoas. Demais setores urbanos "
        f"({_fmt_int(int(row_dem['setores']))} setores): percentil 5 de "
        f"{_fmt_pessoas_1_0(float(row_dem['p5']))}, 1º quartil de "
        f"{_fmt_pessoas_1_0(float(row_dem['Q1']))}, mediana de "
        f"{_fmt_pessoas_1_0(float(row_dem['mediana']))}, 3º quartil de "
        f"{_fmt_pessoas_1_0(float(row_dem['Q3']))}, percentil 95 de "
        f"{_fmt_pessoas_1_0(float(row_dem['p95']))} e maior setor com "
        f"{_fmt_int(int(row_dem['maior']))} pessoas."
    )

    assert titulo not in alt, "O texto alternativo não deve repetir o título."
    _checar_vocabulario_1_0(legenda)
    _checar_vocabulario_1_0(alt)
    return legenda, alt


def verificar_dados_boxplot_populacao_1_0(
    fig: Figure,
    df_resumo: pd.DataFrame,
    n_hab: int,
    pop_hab: int,
) -> None:
    """Verifica silenciosamente geometria, quantis desenhados, cores e textos do boxplot."""
    verificar_texto_figura(fig)

    assert math.isclose(fig.get_figwidth(), config.FIG_LARGURA_COLUNA_IN, abs_tol=1e-6), (
        f"Largura incorreta: {fig.get_figwidth()}"
    )
    assert len(fig.axes) == 1, f"Esperado 1 eixo, encontrados {len(fig.axes)}."
    ax = fig.axes[0]

    assert not ax.spines["top"].get_visible()
    assert not ax.spines["right"].get_visible()
    assert not ax.spines["left"].get_visible()
    assert not any(gl.get_visible() for gl in ax.get_xgridlines() + ax.get_ygridlines())

    ticks_esp, teto_esp = _eixo_boxplot_populacao_1_0(float(df_resumo["p95"].max()))
    assert math.isclose(ax.get_xlim()[0], 0.0, abs_tol=1e-6)
    assert math.isclose(ax.get_xlim()[1], teto_esp, abs_tol=1e-6)
    assert list(ax.get_xticks()) == [float(t) for t in ticks_esp]
    bounds = ax.spines["bottom"].get_bounds()
    assert bounds is not None
    assert math.isclose(bounds[0], 0.0, abs_tol=1e-6)
    assert math.isclose(bounds[1], teto_esp, abs_tol=1e-6)

    linhas_gid = {ln.get_gid(): ln for ln in ax.get_lines() if ln.get_gid()}
    textos_visiveis = [
        t
        for t in fig.findobj(mpl.text.Text)
        if t.get_visible() and t.get_text().strip() != ""
    ]
    textos_gid = {t.get_gid(): t for t in textos_visiveis if t.get_gid()}

    specs = (
        (0, "fcu", 1.0, config.COR_BARRA_LIMIAR),
        (1, "demais", 0.0, config.COR_DEMAIS_SETORES_URBANOS),
    )
    for idx, chave, y_pos, cor_esp in specs:
        row = df_resumo.iloc[idx]
        cor_hex = cor_esp.upper()

        ln_w = linhas_gid[f"whisker_{chave}"]
        xd_w = [float(v) for v in ln_w.get_xdata()]
        yd_w = [float(v) for v in ln_w.get_ydata()]
        assert math.isclose(xd_w[0], float(row["p5"]), abs_tol=1e-6)
        assert math.isclose(xd_w[1], float(row["p95"]), abs_tol=1e-6)
        assert all(math.isclose(v, y_pos, abs_tol=1e-6) for v in yd_w)
        lw_w = float(ln_w.get_linewidth())
        assert 0.6 - 1e-6 <= lw_w <= 1.5 + 1e-6
        assert mcolors.to_hex(ln_w.get_color()).upper() == cor_hex

        ln_q = linhas_gid[f"iqr_{chave}"]
        xd_q = [float(v) for v in ln_q.get_xdata()]
        yd_q = [float(v) for v in ln_q.get_ydata()]
        assert math.isclose(xd_q[0], float(row["Q1"]), abs_tol=1e-6)
        assert math.isclose(xd_q[1], float(row["Q3"]), abs_tol=1e-6)
        assert all(math.isclose(v, y_pos, abs_tol=1e-6) for v in yd_q)
        lw_q = float(ln_q.get_linewidth())
        assert 0.6 - 1e-6 <= lw_q <= 1.5 + 1e-6
        assert lw_q > lw_w
        assert mcolors.to_hex(ln_q.get_color()).upper() == cor_hex

        pt_m = linhas_gid[f"mediana_ponto_{chave}"]
        xd_m = [float(v) for v in pt_m.get_xdata()]
        yd_m = [float(v) for v in pt_m.get_ydata()]
        assert len(xd_m) == 1 and math.isclose(xd_m[0], float(row["mediana"]), abs_tol=1e-6)
        assert len(yd_m) == 1 and math.isclose(yd_m[0], y_pos, abs_tol=1e-6)
        assert mcolors.to_hex(pt_m.get_markerfacecolor()).upper() == cor_hex

        txt_m = textos_gid[f"mediana_texto_{chave}"]
        assert txt_m.get_text() == _fmt_pessoas_1_0(float(row["mediana"]))
        assert math.isclose(float(txt_m.get_position()[0]), float(row["mediana"]), abs_tol=1e-6)

        assert textos_gid[f"setores_texto_{chave}"].get_text() == _fmt_int(int(row["setores"]))
        assert textos_gid[f"maior_texto_{chave}"].get_text() == _fmt_int(int(row["maior"]))

    titulo_obj = textos_gid["titulo"]
    subtitulo_obj = textos_gid["subtitulo"]
    nota_obj = textos_gid["nota"]
    rodape_obj = textos_gid["rodape"]

    assert "\n" not in subtitulo_obj.get_text()
    assert _fmt_int(n_hab) in subtitulo_obj.get_text()
    assert _fmt_int(pop_hab) in subtitulo_obj.get_text()

    rodape_txt = rodape_obj.get_text()
    assert "\n" not in rodape_txt
    assert "IBGE, Censo Demográfico 2022" in rodape_txt
    assert config.COL_POP_MALHA in rodape_txt
    assert "CD_FCU" in rodape_txt
    assert "EPSG" not in rodape_txt.upper()

    assert math.isclose(
        float(nota_obj.get_position()[0]),
        float(titulo_obj.get_position()[0]),
        abs_tol=1e-6,
    )
    renderer = fig.canvas.get_renderer()
    bb_nota = nota_obj.get_window_extent(renderer=renderer)
    bb_rodape = rodape_obj.get_window_extent(renderer=renderer)
    bb_xlabel = ax.xaxis.label.get_window_extent(renderer=renderer)
    assert bb_nota.y1 <= bb_xlabel.y0
    assert bb_nota.y0 >= bb_rodape.y1

    cores_texto_permitidas = {"#000000", "#333333"}
    for t in textos_visiveis:
        conteudo = t.get_text()
        cor_t = mcolors.to_hex(t.get_color()).upper()
        assert cor_t in cores_texto_permitidas, (
            f"Cor de texto não permitida ({cor_t}): '{conteudo}'"
        )
        _checar_vocabulario_1_0(conteudo)
        if t is not rodape_obj:
            assert config.COL_POP_MALHA not in conteudo
            assert "CD_FCU" not in conteudo


def plotar_boxplot_populacao_1_0(
    gdf_urb: gpd.GeoDataFrame | pd.DataFrame,
) -> tuple[Figure, str]:
    """Boxplot horizontal estilo Tufte da população residente por setor nos dois grupos."""
    aplicar_estilo_tufte()

    df_hab = gdf_urb.loc[~gdf_urb["sem_moradores"]]
    n_hab = len(df_hab)
    pop_hab = int(df_hab["pop_total"].sum())
    df_resumo = resumir_populacao_setores_1_0(gdf_urb)

    ticks, teto_eixo = _eixo_boxplot_populacao_1_0(float(df_resumo["p95"].max()))
    titulo = montar_titulo_boxplot_populacao_1_0(
        float(df_resumo.iloc[0]["mediana"]),
        float(df_resumo.iloc[1]["mediana"]),
    )

    fig, ax = plt.subplots(figsize=(config.FIG_LARGURA_COLUNA_IN, 4.2))
    fig.subplots_adjust(left=0.25, right=0.70, top=0.71, bottom=0.39)
    trans_col = blended_transform_factory(fig.transFigure, ax.transData)

    configs_linhas = (
        (0, "fcu", 1.0, config.COR_BARRA_LIMIAR, "Favelas e\nComunidades Urbanas"),
        (1, "demais", 0.0, config.COR_DEMAIS_SETORES_URBANOS, "Demais setores\nurbanos"),
    )

    for idx, chave, y_pos, cor, _ in configs_linhas:
        row = df_resumo.iloc[idx]
        p5 = float(row["p5"])
        q1 = float(row["Q1"])
        med = float(row["mediana"])
        q3 = float(row["Q3"])
        p95 = float(row["p95"])

        ax.plot(
            [p5, p95],
            [y_pos, y_pos],
            color=cor,
            linewidth=0.6,
            solid_capstyle="butt",
            zorder=2,
            clip_on=False,
            gid=f"whisker_{chave}",
        )
        ax.plot(
            [q1, q3],
            [y_pos, y_pos],
            color=cor,
            linewidth=1.5,
            solid_capstyle="butt",
            zorder=3,
            clip_on=False,
            gid=f"iqr_{chave}",
        )
        ax.plot(
            [med],
            [y_pos],
            marker="o",
            markersize=5.0,
            linestyle="none",
            markerfacecolor=cor,
            markeredgecolor="#FFFFFF",
            markeredgewidth=0.6,
            zorder=4,
            clip_on=False,
            gid=f"mediana_ponto_{chave}",
        )
        ax.text(
            med,
            y_pos + 0.13,
            _fmt_pessoas_1_0(med),
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#000000",
            gid=f"mediana_texto_{chave}",
        )
        ax.text(
            0.82,
            y_pos,
            _fmt_int(int(row["setores"])),
            transform=trans_col,
            ha="right",
            va="center",
            fontsize=8.5,
            color="#000000",
            gid=f"setores_texto_{chave}",
        )
        ax.text(
            0.98,
            y_pos,
            _fmt_int(int(row["maior"])),
            transform=trans_col,
            ha="right",
            va="center",
            fontsize=8.5,
            color="#000000",
            gid=f"maior_texto_{chave}",
        )

    ax.text(
        0.82,
        1.40,
        "Setores",
        transform=trans_col,
        ha="right",
        va="bottom",
        fontsize=8.5,
        color="#333333",
        gid="cab_setores",
    )
    ax.text(
        0.98,
        1.40,
        "Maior setor\n(pessoas)",
        transform=trans_col,
        ha="right",
        va="bottom",
        fontsize=8.5,
        color="#333333",
        linespacing=1.15,
        gid="cab_maior",
    )

    ax.set_yticks([cfg[2] for cfg in configs_linhas])
    ax.set_yticklabels([cfg[4] for cfg in configs_linhas], fontsize=8.5, color="#000000")
    ax.tick_params(axis="y", length=0, pad=8, colors="#000000")

    ax.set_xlim(0.0, teto_eixo)
    ax.set_ylim(-0.45, 1.55)
    ax.set_xticks(ticks)
    ax.set_xticklabels([_fmt_int(t) for t in ticks], fontsize=8.5, color="#333333")
    ax.tick_params(axis="x", colors="#333333")
    aplicar_range_frame(ax, x_bounds=(0.0, teto_eixo), y_bounds=None)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.spines["bottom"].set_color("#333333")
    ax.set_xlabel(
        "População residente por setor (pessoas)",
        fontsize=8.5,
        color="#333333",
        labelpad=5,
    )

    fig.text(
        0.02,
        0.965,
        textwrap.fill(titulo, width=76),
        ha="left",
        va="top",
        fontsize=10.0,
        color="#000000",
        linespacing=1.22,
        gid="titulo",
    )
    fig.text(
        0.02,
        0.845,
        (
            f"Base: {_fmt_int(n_hab)} setores censitários urbanos com moradores "
            f"({_fmt_int(pop_hab)} pessoas)"
        ),
        ha="left",
        va="top",
        fontsize=8.5,
        fontstyle="italic",
        color="#333333",
        gid="subtitulo",
    )

    nota_texto = (
        "O ponto marca a mediana (metade dos setores tem população até esse "
        "valor). O traço mais espesso reúne a metade central dos setores, do 1º ao "
        "3º quartil (25% a 75%), e a linha fina vai do percentil 5 ao percentil 95 "
        "(90% dos setores), calculados entre setores, sem ponderação por população. "
        "O eixo horizontal vai até o percentil 95 (encerrando-se no primeiro marco "
        "redondo que o contém), e o maior setor de cada grupo aparece na coluna da "
        "direita."
    )
    fig.text(
        0.02,
        0.235,
        textwrap.fill(nota_texto, width=102),
        ha="left",
        va="top",
        fontsize=8.0,
        color="#333333",
        linespacing=1.25,
        gid="nota",
    )
    fig.text(
        0.02,
        0.025,
        f"Fonte: IBGE, Censo Demográfico 2022 ({config.COL_POP_MALHA}, CD_FCU).",
        ha="left",
        va="bottom",
        fontsize=8.0,
        fontstyle="italic",
        color="#333333",
        gid="rodape",
    )

    verificar_dados_boxplot_populacao_1_0(fig, df_resumo, n_hab=n_hab, pop_hab=pop_hab)
    return fig, titulo


def _fmt_dec(valor: float, casas: int = 1) -> str:
    s = f"{valor:,.{casas}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def plotar_mapa_inventario_2_0(
    gdf_setores: gpd.GeoDataFrame,
    gdf_inventario: gpd.GeoDataFrame,
    gdf_limite_mun: gpd.GeoDataFrame | None = None,
) -> tuple[Figure, str]:
    """Polígonos do inventário sobre contornos dos setores censitários e limite."""
    aplicar_estilo_tufte()

    if gdf_limite_mun is None:
        caminho_malha_raw = config.RAW_DIR / "PB_setores_CD2022.gpkg"
        if caminho_malha_raw.exists():
            gdf_raw = gpd.read_file(caminho_malha_raw)
            jp_raw = gdf_raw[
                gdf_raw["CD_MUN"].astype(str).str.startswith("2507507")
            ].to_crs(gdf_setores.crs)
            gdf_limite_mun = gpd.GeoDataFrame(
                geometry=[jp_raw.union_all()], crs=gdf_setores.crs
            )
        else:
            gdf_limite_mun = gpd.GeoDataFrame(
                geometry=[gdf_setores.union_all()], crs=gdf_setores.crs
            )

    minx, miny, maxx, maxy = gdf_limite_mun.total_bounds
    margem = 0.01 * max(maxx - minx, maxy - miny)
    xlim = (minx - margem, maxx + margem)
    ylim = (miny - margem, maxy + margem)
    dx, dy = xlim[1] - xlim[0], ylim[1] - ylim[0]

    gdf_espacos_desenho = gpd.clip(gdf_inventario, gdf_limite_mun)

    n_total = len(gdf_inventario)
    n_mun = len(gdf_espacos_desenho)
    n_fora = n_total - n_mun

    titulo = f"{_fmt_int(n_mun)} praças e parques mapeados no OSM aparecem no município"

    largura = config.FIG_LARGURA_COLUNA_IN
    topo, rodape = 0.80, 0.42
    ax_w = largura * 0.96
    ax_h = ax_w * dy / dx
    altura = ax_h + topo + rodape
    fig = plt.figure(figsize=(largura, altura))
    ax = fig.add_axes([0.02, rodape / altura, 0.96, ax_h / altura])

    gdf_setores.plot(ax=ax, facecolor="none", edgecolor="#a3a3a3", linewidth=0.25, zorder=1)

    gdf_limite_mun.boundary.plot(ax=ax, color="#444444", linewidth=0.6, zorder=2)

    cor = config.RAMPA_DISTANCIA[0]
    gdf_espacos_desenho.plot(ax=ax, facecolor=cor, edgecolor="none", linewidth=0, zorder=3)

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")

    x_base = xlim[0] + 0.025 * dx
    y_base = ylim[1] - 0.04 * dy
    espaco_y = 0.032 * dy
    w_simbolo = 0.025 * dx
    offset_texto = 0.012 * dx

    itens_chave = [
        ("quadrado", "praças e parques", cor),
        ("linha_fina", "setores censitários", "#a3a3a3"),
        ("linha_limite", "limite do município", "#444444"),
    ]

    for i, (tipo_simb, texto, cor_simb) in enumerate(itens_chave):
        y = y_base - i * espaco_y
        if tipo_simb == "quadrado":
            ax.scatter(
                [x_base + w_simbolo / 2],
                [y],
                marker="s",
                s=32,
                facecolor=cor_simb,
                edgecolor="none",
                zorder=4,
            )
        elif tipo_simb == "linha_fina":
            ax.plot([x_base, x_base + w_simbolo], [y, y], color=cor_simb, linewidth=0.6, zorder=4)
        elif tipo_simb == "linha_limite":
            ax.plot([x_base, x_base + w_simbolo], [y, y], color=cor_simb, linewidth=0.8, zorder=4)

        ax.text(
            x_base + w_simbolo + offset_texto,
            y,
            texto,
            ha="left",
            va="center",
            fontsize=8.5,
            color="#222222",
            zorder=4,
        )

    fig.text(0.02, 1 - 0.10 / altura, titulo, ha="left", va="top", fontsize=10.2, color="#111111")
    fig.text(
        0.02,
        1 - 0.42 / altura,
        (
            f"Base: inventário de {_fmt_int(n_total)} espaços com área mínima de "
            f"{_fmt_int(config.AREA_MINIMA_M2)} m² "
            f"({_fmt_int(n_fora)} ficam fora do município pela margem de 1,5 km)"
        ),
        ha="left",
        va="top",
        fontsize=8.5,
        fontstyle="italic",
        color="#444444",
    )
    fig.text(
        0.02,
        0.14 / altura,
        f"Fonte: OpenStreetMap, {config.OSM_SNAPSHOT[:10]}; IBGE, malha do Censo 2022.",
        ha="left",
        va="bottom",
        fontsize=8.0,
        fontstyle="italic",
        color="#555555",
    )
    return fig, titulo


def plotar_tamanho_espacos_2_0(gdf_inventario: gpd.GeoDataFrame) -> tuple[Figure, str]:
    """Halteres horizontal comparando % dos espaços e % da área por porte."""
    aplicar_estilo_tufte()

    n_total = len(gdf_inventario)
    area_total = float(gdf_inventario["area_m2"].sum())
    area_total_km2 = area_total / 1e6

    portes_cfg = list(config.PORTES_ESPACOS_M2.items())
    dados_portes = []
    for porte, (lo, hi) in portes_cfg:
        sub = gdf_inventario[gdf_inventario["porte"] == porte]
        n = len(sub)
        area = float(sub["area_m2"].sum())
        pct_n = 100.0 * n / n_total
        pct_area = 100.0 * area / area_total
        faixa = _faixa_area_6_0(lo, hi)
        rotulo = f"{faixa}: {proximidade.formatar_numero_br(n, 0)} espaços"
        dados_portes.append(
            {
                "porte": porte,
                "rotulo": rotulo,
                "n": n,
                "pct_n": pct_n,
                "area_m2": area,
                "pct_area": pct_area,
            }
        )

    dados_portes.sort(key=lambda d: d["pct_area"], reverse=True)

    # Cores distinguíveis por daltonismo (Okabe-Ito: azul e laranja-avermelhado)
    cor_area = "#0072b2"
    cor_espacos = "#d55e00"
    cor_espacos_texto = config.COR_LARANJA_TEXTO

    n_linhas = len(dados_portes)
    for idx, d in enumerate(dados_portes):
        d["y"] = float(n_linhas - 1 - idx)

    d_topo = dados_portes[0]
    titulo = (
        f"Os {_fmt_int(d_topo['n'])} maiores espaços somam "
        f"{_fmt_pct(d_topo['pct_area'])} da área mapeada"
    )
    subtitulo = (
        f"Base: inventário de {_fmt_int(n_total)} espaços somando {_fmt_dec(area_total_km2)} km²"
    )
    rodape = f"Fonte: OpenStreetMap, {config.OSM_SNAPSHOT[:10]}."

    fig, ax = plt.subplots(figsize=(config.FIG_LARGURA_COLUNA_IN, 3.2))
    fig.subplots_adjust(left=0.40, right=0.95, top=0.74, bottom=0.22)

    offset_x = 1.4
    offset_y_rotulo = 0.22

    for idx, d in enumerate(dados_portes):
        y = d["y"]
        p_n = d["pct_n"]
        p_a = d["pct_area"]

        ax.plot([min(p_n, p_a), max(p_n, p_a)], [y, y], color="#999999", linewidth=0.7, zorder=1)

        ax.scatter(
            [p_a], [y], s=36, facecolor=cor_area, edgecolor=cor_area, linewidth=0.8, zorder=3
        )
        ax.scatter(
            [p_n], [y], s=36, facecolor=cor_espacos, edgecolor=cor_espacos, linewidth=0.8, zorder=3
        )

        if p_a < p_n:
            ax.text(
                p_a - offset_x,
                y,
                _fmt_pct(p_a),
                ha="right",
                va="center",
                fontsize=8.5,
                color=cor_area,
            )
            ax.text(
                p_n + offset_x,
                y,
                _fmt_pct(p_n),
                ha="left",
                va="center",
                fontsize=8.5,
                color=cor_espacos_texto,
            )
        else:
            ax.text(
                p_n - offset_x,
                y,
                _fmt_pct(p_n),
                ha="right",
                va="center",
                fontsize=8.5,
                color=cor_espacos_texto,
            )
            ax.text(
                p_a + offset_x,
                y,
                _fmt_pct(p_a),
                ha="left",
                va="center",
                fontsize=8.5,
                color=cor_area,
            )

        if idx == 0:
            ax.text(
                p_n,
                y + offset_y_rotulo,
                "espaços",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=cor_espacos_texto,
            )
            ax.text(
                p_a,
                y + offset_y_rotulo,
                "área",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=cor_area,
            )

    ax.set_yticks([d["y"] for d in reversed(dados_portes)])
    ax.set_yticklabels([d["rotulo"] for d in reversed(dados_portes)], fontsize=8.5)
    ax.set_ylim(-0.5, n_linhas - 0.5 + 0.25)

    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.5)
    ax.set_xlabel("Proporção do total (%)", fontsize=9.0, labelpad=6)

    aplicar_range_frame(ax, x_bounds=(0.0, 100.0), y_bounds=(0.0, float(n_linhas - 1)))

    fig.text(0.02, 0.93, titulo, ha="left", va="top", fontsize=10.0, color="#111111")
    fig.text(
        0.02,
        0.85,
        subtitulo,
        ha="left",
        va="top",
        fontsize=8.5,
        fontstyle="italic",
        color="#444444",
    )
    fig.text(
        0.02,
        0.04,
        rodape,
        ha="left",
        va="bottom",
        fontsize=8.0,
        fontstyle="italic",
        color="#555555",
    )

    return fig, titulo


PASSO_TICK_PESSOAS = 100_000
FATOR_XLIM_PESSOAS = 1.32
DESLOCAMENTO_ROTULO_FRAC = 0.018


def _eixo_pessoas_regras(max_valor: float) -> tuple[list[int], float, float]:
    """Calcula ticks em múltiplos de 100.000, xlim superior e deslocamento do rótulo."""
    ultimo_tick = int(np.ceil(max_valor / PASSO_TICK_PESSOAS) * PASSO_TICK_PESSOAS)
    ticks_x = list(range(0, ultimo_tick + 1, PASSO_TICK_PESSOAS))
    xlim_sup = float(max_valor) * FATOR_XLIM_PESSOAS
    offset_val = float(max_valor) * DESLOCAMENTO_ROTULO_FRAC
    return ticks_x, xlim_sup, offset_val


def _rodape_proximidade_3_0() -> str:
    return f"Fonte: IBGE, Censo 2022 ({config.COL_POP_MALHA}); OSM, {config.OSM_SNAPSHOT[:10]}."


def _rodape_territorio_3_0() -> str:
    return f"Fonte: IBGE, malha do Censo 2022; OSM, {config.OSM_SNAPSHOT[:10]}."


def _desenhar_chave_faixas_mapa(
    ax: Axes,
    x_base: float,
    y_caixa: float,
    w_caixa: float,
    h_caixa: float,
    dy: float,
) -> None:
    for i, (cor_fx, rot_fx) in enumerate(
        zip(config.RAMPA_FAIXAS_DISTANCIA, config.FAIXAS_DISTANCIA_ROTULOS, strict=True)
    ):
        rect = mpl.patches.Rectangle(
            (x_base + i * w_caixa, y_caixa),
            w_caixa,
            h_caixa,
            facecolor=cor_fx,
            edgecolor="white",
            linewidth=0.5,
            alpha=1.0,
            zorder=4,
        )
        rect.set_gid("caixa_chave")
        ax.add_patch(rect)
        ax.text(
            x_base + (i + 0.5) * w_caixa,
            y_caixa - 0.007 * dy,
            rot_fx,
            ha="center",
            va="top",
            fontsize=8.0,
            color="#222222",
            zorder=4,
        )


def _desenhar_contornos_e_limite_mapa(
    ax: Axes,
    gdf_contornos_setores: gpd.GeoDataFrame,
    gdf_limite_mun: gpd.GeoDataFrame,
    zorder_contornos: int = 1,
    zorder_limite: int = 2,
) -> None:
    gdf_contornos_setores.plot(
        ax=ax,
        facecolor="none",
        edgecolor="#a3a3a3",
        linewidth=0.25,
        zorder=zorder_contornos,
    )
    gdf_limite_mun.boundary.plot(
        ax=ax,
        color="#444444",
        linewidth=0.6,
        zorder=zorder_limite,
    )


def _desenhar_nota_e_rodape(
    fig: Figure,
    texto_nota: str,
    texto_rodape: str,
    altura: float,
    y_rodape_pol: float = 0.11,
    x: float = 0.02,
) -> None:
    y_rodape = y_rodape_pol / altura
    dist_nota_rodape_pol = 1.4 * 8.0 / 72.0
    y_nota = y_rodape + dist_nota_rodape_pol / altura
    fig.text(
        x,
        y_nota,
        texto_nota,
        ha="left",
        va="bottom",
        fontsize=8.0,
        fontstyle="italic",
        color="#555555",
    )
    fig.text(
        x,
        y_rodape,
        texto_rodape,
        ha="left",
        va="bottom",
        fontsize=8.0,
        fontstyle="italic",
        color="#555555",
    )


def _verificar_dados_barras_3_0(
    ax: Axes,
    df_hab: pd.DataFrame,
    df_faixas: pd.DataFrame,
) -> None:
    barras = list(ax.patches)
    if len(barras) != len(config.FAIXAS_DISTANCIA_ROTULOS):
        raise ValueError("Nº de barras != nº de faixas.")
    if not all(abs(float(b.get_x())) < 1e-9 for b in barras):
        raise ValueError("Barra não começa em zero.")

    larguras_barras = [int(round(float(b.get_width()))) for b in barras]
    l0_cfg, l1_cfg = config.LIMIARES_DISTANCIA_M
    s_dist_hab, s_pop_hab = df_hab["dist_min_m"], df_hab["pop_total"]
    pops_recontadas = [
        int(s_pop_hab[s_dist_hab <= l0_cfg].sum()),
        int(s_pop_hab[(s_dist_hab > l0_cfg) & (s_dist_hab <= l1_cfg)].sum()),
        int(s_pop_hab[s_dist_hab > l1_cfg].sum()),
    ]
    if larguras_barras != pops_recontadas:
        raise ValueError(f"Larguras {larguras_barras} != recontagem {pops_recontadas}.")
    if sum(larguras_barras) != int(df_hab["pop_total"].sum()):
        raise ValueError("Soma das barras != população total da base.")

    centros_y = [float(b.get_y() + b.get_height() / 2.0) for b in barras]
    if not all(centros_y[i] > centros_y[i + 1] for i in range(len(centros_y) - 1)):
        raise ValueError("Ordem vertical invertida.")
    if not all(
        larguras_barras[i] > larguras_barras[i + 1] for i in range(len(larguras_barras) - 1)
    ):
        raise ValueError("Ordem decrescente das barras incorreta.")


def _verificar_dados_pirulitos_3_0(
    ax: Axes,
    df_escada: pd.DataFrame,
) -> None:
    """Verifica silenciosamente a integridade dos dados desenhados nos pirulitos de limiares."""
    populacoes = [int(v) for v in df_escada["populacao"]]
    hastes = [
        line
        for line in ax.lines
        if len(line.get_xdata()) == 2
        and abs(float(line.get_ydata()[0]) - float(line.get_ydata()[1])) < 1e-9
    ]
    if len(hastes) != len(populacoes):
        raise ValueError(f"Nº de hastes ({len(hastes)}) != nº de limiares ({len(populacoes)}).")
    for haste, pop_esp in zip(hastes, populacoes, strict=True):
        xs = haste.get_xdata()
        if abs(float(xs[0])) > 1e-9:
            raise ValueError("Haste do pirulito não parte de zero.")
        if abs(float(xs[1]) - float(pop_esp)) > 1e-9:
            raise ValueError("Comprimento da haste difere da população calculada.")



def plotar_barras_faixas_distancia_3_0(gdf_setores: gpd.GeoDataFrame) -> tuple[Figure, str]:
    """Desenha barras horizontais da população urbana por faixa de distância."""
    aplicar_estilo_tufte()

    df_hab = gdf_setores.loc[~gdf_setores["sem_moradores"]]
    n_hab = len(df_hab)
    pop_hab = int(df_hab["pop_total"].sum())
    dist_max = float(df_hab["dist_min_m"].max())

    df_resumo = proximidade.resumo_faixas(
        df_hab,
        col_pop="pop_total",
        col_faixa="faixa_distancia",
        rotulos_amigaveis=True,
    )
    df_faixas = df_resumo.loc[df_resumo["faixa"] != "Total"].reset_index(drop=True)

    pct_ate_400 = float(df_faixas.loc[0, "pct_pop"])
    lim_0 = int(round(config.LIMIARES_DISTANCIA_M[0]))
    titulo = (
        f"{proximidade.formatar_numero_br(pct_ate_400, 2)}% da população urbana vive a "
        f"até {proximidade.formatar_numero_br(lim_0, 0)} m de uma praça ou parque mapeado no OSM"
    )
    subtitulo = (
        f"Base: {proximidade.formatar_numero_br(pop_hab, 0)} pessoas em "
        f"{proximidade.formatar_numero_br(n_hab, 0)} setores urbanos com moradores"
    )

    altura_base = 3.6
    delta_altura = 0.15
    altura = altura_base + delta_altura
    fig, ax = plt.subplots(figsize=(config.FIG_LARGURA_COLUNA_IN, altura))
    fig.subplots_adjust(
        left=0.25,
        right=0.96,
        top=1.0 - (1.0 - 0.73) * altura_base / altura,
        bottom=(0.23 * altura_base + delta_altura) / altura,
    )

    n_barras = len(df_faixas)
    y_positions = [float(n_barras - 1 - i) for i in range(n_barras)]
    populacoes = [int(v) for v in df_faixas["populacao"]]
    percentuais = [float(v) for v in df_faixas["pct_pop"]]
    rotulos_cat = [str(v) for v in df_faixas["faixa"]]

    max_val = float(max(populacoes))
    ticks_x, xlim_sup, offset_val = _eixo_pessoas_regras(max_val)
    x_cat = -1.25 * offset_val

    ax.barh(
        y_positions,
        populacoes,
        height=0.52,
        left=0.0,
        color=list(config.RAMPA_FAIXAS_DISTANCIA),
        edgecolor="none",
        zorder=3,
    )

    ax.plot(
        [0.0, 0.0],
        [min(y_positions) - 0.32, max(y_positions) + 0.32],
        color="#333333",
        linewidth=0.6,
        clip_on=False,
        zorder=4,
    )

    for idx, (y_pos, pop, pct, rot_cat) in enumerate(
        zip(y_positions, populacoes, percentuais, rotulos_cat, strict=True)
    ):
        if idx < n_barras - 1:
            ax.text(
                x_cat,
                y_pos,
                rot_cat,
                ha="right",
                va="center",
                fontsize=9.0,
                color="#222222",
                clip_on=False,
            )
        else:
            ax.text(
                x_cat,
                y_pos + 0.09,
                rot_cat,
                ha="right",
                va="center",
                fontsize=9.0,
                color="#222222",
                clip_on=False,
            )
            ax.text(
                x_cat,
                y_pos - 0.21,
                f"vai até {proximidade.formatar_numero_br(dist_max, 1)} m",
                ha="right",
                va="center",
                fontsize=8.0,
                fontstyle="italic",
                color="#555555",
                clip_on=False,
            )

        texto_val = (
            f"{proximidade.formatar_numero_br(pop, 0)} "
            f"({proximidade.formatar_numero_br(pct, 2)}%)"
        )
        ax.text(
            float(pop) + offset_val,
            y_pos,
            texto_val,
            ha="left",
            va="center",
            fontsize=8.5,
            color="#222222",
        )

    ax.set_yticks([])
    ax.set_xlim(0.0, xlim_sup)
    ax.set_ylim(min(y_positions) - 0.50, max(y_positions) + 0.45)
    ax.set_xticks(ticks_x)
    ax.set_xticklabels(
        [proximidade.formatar_numero_br(t, 0) for t in ticks_x],
        fontsize=8.5,
    )
    ax.set_xlabel("Pessoas", fontsize=9.0, labelpad=6)

    aplicar_range_frame(ax, x_bounds=(0.0, float(ticks_x[-1])), y_bounds=None)
    ax.spines["bottom"].set_linewidth(0.6)

    y_titulo = 1.0 - (1.0 - 0.93) * altura_base / altura
    y_subtitulo = 1.0 - (1.0 - 0.84) * altura_base / altura
    fig.text(0.02, y_titulo, titulo, ha="left", va="top", fontsize=9.8, color="#111111")
    fig.text(
        0.02,
        y_subtitulo,
        subtitulo,
        ha="left",
        va="top",
        fontsize=8.5,
        fontstyle="italic",
        color="#444444",
    )

    texto_nota = "Distância em linha reta do setor à borda da praça ou parque mais próximo."
    _desenhar_nota_e_rodape(fig, texto_nota, _rodape_proximidade_3_0(), altura=altura)

    _verificar_dados_barras_3_0(ax, df_hab, df_faixas)
    verificar_texto_figura(fig)
    return fig, titulo


def plotar_pirulitos_limiares_distancia_3_0(
    gdf_setores: gpd.GeoDataFrame,
) -> tuple[Figure, str]:
    """Desenha pirulitos horizontais da população acima de cada limiar de distância."""
    aplicar_estilo_tufte()

    df_hab = gdf_setores.loc[~gdf_setores["sem_moradores"]]
    n_hab = len(df_hab)
    pop_hab = int(df_hab["pop_total"].sum())

    df_escada = proximidade.populacao_acima_de_limiares(
        df_hab["dist_min_m"],
        df_hab["pop_total"],
        limiares=config.LIMIARES_ESCADA_DISTANCIA_M,
    )

    lim_0 = config.LIMIARES_DISTANCIA_M[0]
    lim_1 = config.LIMIARES_DISTANCIA_M[1]
    pct_400 = float(df_escada.loc[df_escada["limiar_m"] == lim_0, "pct"].iloc[0])
    pct_800 = float(df_escada.loc[df_escada["limiar_m"] == lim_1, "pct"].iloc[0])

    lim_0_txt = proximidade.formatar_numero_br(lim_0, 0)
    lim_1_txt = proximidade.formatar_numero_br(lim_1, 0)
    pct_400_txt = proximidade.formatar_numero_br(pct_400, 2)
    pct_800_txt = proximidade.formatar_numero_br(pct_800, 2)

    titulo = (
        f"{pct_400_txt}% da população urbana vive a mais de {lim_0_txt} m e "
        f"{pct_800_txt}% a mais de {lim_1_txt} m de uma praça ou parque mapeado no OSM"
    )
    titulo_fig = (
        f"{pct_400_txt}% da população urbana vive a mais de {lim_0_txt} m e "
        f"{pct_800_txt}% a mais de {lim_1_txt} m\n"
        "de uma praça ou parque mapeado no OSM"
    )
    subtitulo = (
        f"Base: {proximidade.formatar_numero_br(pop_hab, 0)} pessoas em "
        f"{proximidade.formatar_numero_br(n_hab, 0)} setores urbanos com moradores"
    )

    altura_base = 4.4
    delta_altura = 0.10
    altura = altura_base + delta_altura
    fig, ax = plt.subplots(figsize=(config.FIG_LARGURA_COLUNA_IN, altura))
    fig.subplots_adjust(
        left=0.22,
        right=0.86,
        top=1.0 - (1.0 - 0.72) * altura_base / altura,
        bottom=(0.22 * altura_base + delta_altura) / altura,
    )

    n_linhas = len(df_escada)
    y_positions = [float(n_linhas - 1 - i) for i in range(n_linhas)]
    limiares_vals = [float(v) for v in df_escada["limiar_m"]]
    populacoes = [int(v) for v in df_escada["populacao"]]
    percentuais = [float(v) for v in df_escada["pct"]]
    n_setores_vals = [int(v) for v in df_escada["n_setores"]]

    max_val = float(max(populacoes))
    ticks_x, xlim_sup, offset_val = _eixo_pessoas_regras(max_val)
    x_cat = -1.25 * offset_val
    x_col_setores = xlim_sup * 1.13

    for y_pos, lim_m, pop, pct, n_set in zip(
        y_positions, limiares_vals, populacoes, percentuais, n_setores_vals, strict=True
    ):
        ax.plot(
            [0.0, float(pop)],
            [y_pos, y_pos],
            color=config.COR_CINZA_BASE,
            linewidth=0.9,
            zorder=2,
        )
        ax.text(
            x_cat,
            y_pos,
            f"Mais de {proximidade.formatar_numero_br(lim_m, 0)} m",
            ha="right",
            va="center",
            fontsize=8.5,
            color="#222222",
            clip_on=False,
        )
        ax.text(
            float(pop) + offset_val,
            y_pos,
            (
                f"{proximidade.formatar_numero_br(pop, 0)} "
                f"({proximidade.formatar_numero_br(pct, 2)}%)"
            ),
            ha="left",
            va="center",
            fontsize=8.5,
            color="#222222",
        )
        ax.text(
            x_col_setores,
            y_pos,
            proximidade.formatar_numero_br(n_set, 0),
            ha="right",
            va="center",
            fontsize=8.5,
            color="#444444",
            clip_on=False,
        )

    ax.scatter(
        [float(p) for p in populacoes],
        y_positions,
        s=24,
        facecolor=config.COR_CINZA_BASE,
        edgecolor=config.COR_CINZA_BASE,
        linewidth=0.8,
        zorder=3,
    )

    ax.plot(
        [0.0, 0.0],
        [min(y_positions) - 0.35, max(y_positions) + 0.35],
        color="#333333",
        linewidth=0.6,
        clip_on=False,
        zorder=4,
    )

    ax.text(
        x_col_setores,
        max(y_positions) + 0.68,
        "Setores",
        ha="right",
        va="center",
        fontsize=8.5,
        color="#444444",
        clip_on=False,
    )

    ax.set_yticks([])
    ax.set_xlim(0.0, xlim_sup)
    ax.set_ylim(min(y_positions) - 0.55, max(y_positions) + 0.88)
    ax.set_xticks(ticks_x)
    ax.set_xticklabels(
        [proximidade.formatar_numero_br(t, 0) for t in ticks_x],
        fontsize=8.5,
    )
    ax.set_xlabel("Pessoas", fontsize=9.0, labelpad=6)

    aplicar_range_frame(ax, x_bounds=(0.0, float(ticks_x[-1])), y_bounds=None)
    ax.spines["bottom"].set_linewidth(0.6)

    fig.canvas.draw()

    y_titulo = 1.0 - (1.0 - 0.94) * altura_base / altura
    fig.text(0.02, y_titulo, titulo_fig, ha="left", va="top", fontsize=9.8, color="#111111")
    # Mantém distância absoluta (em pol) do subtítulo ao título igual à da figura de barras.
    dist_tit_sub_pol = (0.93 - 0.84) * 3.6
    espaco_linha_tit_pol = 1.2 * 9.8 / 72.0
    y_subtitulo = y_titulo - (espaco_linha_tit_pol + dist_tit_sub_pol) / altura
    fig.text(
        0.02,
        y_subtitulo,
        subtitulo,
        ha="left",
        va="top",
        fontsize=8.5,
        fontstyle="italic",
        color="#444444",
    )

    texto_nota = (
        "Cada linha já inclui as pessoas das linhas abaixo dela; "
        "por isso as linhas não se somam.\n"
        "Distância em linha reta do setor à borda da praça ou parque mais próximo."
    )
    _desenhar_nota_e_rodape(fig, texto_nota, _rodape_proximidade_3_0(), altura=altura)

    _verificar_dados_pirulitos_3_0(ax, df_escada)
    verificar_texto_figura(fig)
    return fig, titulo


def raio_proporcional(
    populacao: float | int | Sequence[float] | np.ndarray,
    pop_maxima: float | int,
    raio_maximo: float | int,
) -> np.ndarray:
    """Calcula raios com área proporcional à população, sem fator perceptual nem mínimo."""
    arr_pop = np.asarray(populacao, dtype=float)
    p_max = float(pop_maxima)
    r_max = float(raio_maximo)

    if np.isnan(arr_pop).any() or np.isnan(p_max) or np.isnan(r_max):
        raise ValueError("Valores de população ou raio não podem conter NaN.")
    if (arr_pop < 0.0).any():
        raise ValueError("A população não pode ser negativa.")
    if p_max <= 0.0:
        raise ValueError("A população máxima deve ser estritamente maior que zero.")
    if r_max <= 0.0:
        raise ValueError("O raio máximo deve ser estritamente maior que zero.")

    return np.sqrt(arr_pop / p_max) * r_max


def valores_chave_tamanho(pop_maxima: float | int) -> list[int]:
    """Devolve 4 valores estritamente crescentes da sequência {1, 2, 5} x 10^k até o máximo."""
    p_max = float(pop_maxima)
    if np.isnan(p_max) or np.isinf(p_max):
        raise ValueError("A população máxima deve ser um número finito válido.")
    if p_max <= 0.0:
        raise ValueError("A população máxima deve ser maior ou igual a 10.")

    candidatos: list[float] = []
    k = -1
    while (10.0**k) <= p_max:
        base = 10.0**k
        for mult in (1.0, 2.0, 5.0):
            val = mult * base
            if val <= p_max:
                candidatos.append(val)
        k += 1

    if len(candidatos) < 4 or candidatos[-4] < 1.0:
        raise ValueError(
            f"O menor dos 4 valores da chave de tamanho seria < 1 (máximo={pop_maxima})."
        )

    return [int(round(v)) for v in candidatos[-4:]]


def _verificar_dados_mapa_circulos_3_0(
    ax: Axes,
    gdf_setores: gpd.GeoDataFrame,
    gdf_contornos_setores: gpd.GeoDataFrame,
    vals_chave: Sequence[int],
) -> None:
    """Verifica silenciosamente a integridade dos dados desenhados no mapa de círculos."""
    circulos_dados = [
        p
        for p in ax.patches
        if isinstance(p, mpl.patches.Circle) and p.get_gid() == "circulo_dado"
    ]
    circulos_chave = [
        p
        for p in ax.patches
        if isinstance(p, mpl.patches.Circle) and p.get_gid() == "circulo_chave"
    ]

    df_mor = gdf_setores[~gdf_setores["sem_moradores"]].copy()
    df_sem = gdf_setores[gdf_setores["sem_moradores"]]

    if len(circulos_dados) != len(df_mor):
        raise ValueError("Quantidade de círculos de dados difere dos setores com moradores.")
    if int((df_mor["pop_total"] <= 0).sum()) != 0:
        raise ValueError("Há setores sem moradores incluídos nos círculos de dados.")
    if len(df_sem) > 0:
        pts_sem = df_sem.geometry.representative_point()
        centros_set = {
            (round(float(c.center[0]), 3), round(float(c.center[1]), 3))
            for c in circulos_dados
        }
        for x_s, y_s in zip(pts_sem.x, pts_sem.y):
            if (round(float(x_s), 3), round(float(y_s), 3)) in centros_set:
                raise ValueError("Setor sem moradores recebeu círculo no mapa.")

    df_ord = df_mor.sort_values(
        by=["pop_total", "CD_SETOR"], ascending=[False, True]
    ).reset_index(drop=True)
    pops_ord = df_ord["pop_total"].to_numpy(dtype=float)
    raios_desenho = np.array([float(c.get_radius()) for c in circulos_dados], dtype=float)

    if not np.all(np.diff(pops_ord) <= 0) or not np.all(np.diff(raios_desenho) <= 1e-12):
        raise ValueError("Ordem de desenho dos círculos não é não crescente em população.")

    areas_dados = math.pi * (raios_desenho**2)
    razoes_dados = areas_dados / pops_ord
    if not np.allclose(razoes_dados, razoes_dados[0], rtol=1e-9, atol=1e-12):
        raise ValueError("Razão área/população não é constante nos círculos de dados.")

    if len(circulos_chave) != 4:
        raise ValueError("A chave de tamanho deve conter exatamente 4 círculos.")
    raios_chave = np.array([float(c.get_radius()) for c in circulos_chave], dtype=float)
    areas_chave = math.pi * (raios_chave**2)
    razoes_chave = areas_chave / np.asarray(vals_chave, dtype=float)
    if not np.allclose(razoes_chave, razoes_dados[0], rtol=1e-9, atol=1e-12):
        raise ValueError("Razão área/população nos círculos da chave difere dos dados.")

    idx_maior = int(np.argmax(raios_desenho))
    if pops_ord[idx_maior] != float(df_mor["pop_total"].max()):
        raise ValueError("O maior círculo não pertence ao setor de maior população.")

    l1, l2 = config.LIMIARES_DISTANCIA_M
    rgba_ate_400 = mpl.colors.to_rgba(config.RAMPA_FAIXAS_DISTANCIA[0], alpha=1.0)
    rgba_400_800 = mpl.colors.to_rgba(config.RAMPA_FAIXAS_DISTANCIA[1], alpha=1.0)
    rgba_acima_800 = mpl.colors.to_rgba(config.RAMPA_FAIXAS_DISTANCIA[2], alpha=1.0)

    contagem_cor = {"ate_400": 0, "400_800": 0, "acima_800": 0}
    pop_cor = {"ate_400": 0, "400_800": 0, "acima_800": 0}

    for i, c in enumerate(circulos_dados):
        d_m = float(df_ord.loc[i, "dist_min_m"])
        pop_i = int(df_ord.loc[i, "pop_total"])
        if d_m <= l1:
            fx_esp, cor_esp = "ate_400", rgba_ate_400
        elif d_m <= l2:
            fx_esp, cor_esp = "400_800", rgba_400_800
        else:
            fx_esp, cor_esp = "acima_800", rgba_acima_800

        if not np.allclose(c.get_facecolor(), cor_esp, atol=1e-4):
            raise ValueError(f"Cor do círculo {i} diverge da faixa recalculada ({fx_esp}).")
        contagem_cor[fx_esp] += 1
        pop_cor[fx_esp] += pop_i

    for fx_cod, lim_inf, lim_sup in (
        ("ate_400", -math.inf, l1),
        ("400_800", l1, l2),
        ("acima_800", l2, math.inf),
    ):
        mask_fx = (df_mor["dist_min_m"] > lim_inf) & (df_mor["dist_min_m"] <= lim_sup)
        n_esp = int(mask_fx.sum())
        pop_esp = int(df_mor.loc[mask_fx, "pop_total"].sum())
        if contagem_cor[fx_cod] != n_esp or pop_cor[fx_cod] != pop_esp:
            raise ValueError(f"Totais por cor na faixa {fx_cod} divergem da tabela 3.0 (a).")

    pts_rep_ord = df_ord.geometry.representative_point()
    xs_centros = np.array([float(c.center[0]) for c in circulos_dados], dtype=float)
    ys_centros = np.array([float(c.center[1]) for c in circulos_dados], dtype=float)
    if not np.allclose(xs_centros, pts_rep_ord.x.to_numpy(dtype=float), atol=1e-6):
        raise ValueError("Coordenada X dos círculos difere do ponto representativo.")
    if not np.allclose(ys_centros, pts_rep_ord.y.to_numpy(dtype=float), atol=1e-6):
        raise ValueError("Coordenada Y dos círculos difere do ponto representativo.")
    if "x_ponto" in df_ord.columns and "y_ponto" in df_ord.columns:
        if not np.allclose(xs_centros, df_ord["x_ponto"].to_numpy(dtype=float), atol=1e-6):
            raise ValueError("Coordenada X dos círculos difere de x_ponto.")
        if not np.allclose(ys_centros, df_ord["y_ponto"].to_numpy(dtype=float), atol=1e-6):
            raise ValueError("Coordenada Y dos círculos difere de y_ponto.")

    if not ax.collections or len(ax.collections[0].get_paths()) != len(gdf_contornos_setores):
        raise ValueError("Número de polígonos de contorno desenhados difere da malha municipal.")


def plotar_mapa_circulos_populacao_3_0(
    gdf_setores: gpd.GeoDataFrame,
    gdf_contornos_setores: gpd.GeoDataFrame | None = None,
    gdf_limite_mun: gpd.GeoDataFrame | None = None,
) -> tuple[Figure, str, dict[str, Any]]:
    """Desenha mapa de círculos proporcionais à população por faixa de distância."""
    aplicar_estilo_tufte()

    if gdf_contornos_setores is None:
        caminho_malha_raw = config.RAW_DIR / config.IBGE_MALHA_PB_FILENAME
        if caminho_malha_raw.exists():
            gdf_raw = gpd.read_file(caminho_malha_raw)
            gdf_contornos_setores = gdf_raw[
                gdf_raw["CD_MUN"].astype(str).str.startswith(config.CD_MUN_JP)
            ].to_crs(gdf_setores.crs)
        else:
            gdf_contornos_setores = gdf_setores

    if gdf_limite_mun is None:
        gdf_limite_mun = gpd.GeoDataFrame(
            geometry=[gdf_contornos_setores.union_all()], crs=gdf_setores.crs
        )

    minx, miny, maxx, maxy = gdf_limite_mun.total_bounds
    margem = 0.01 * max(maxx - minx, maxy - miny)
    xlim = (minx - margem, maxx + margem)
    ylim = (miny - margem, maxy + margem)
    dx, dy = xlim[1] - xlim[0], ylim[1] - ylim[0]

    largura = config.FIG_LARGURA_COLUNA_IN
    topo, rodape = 0.82, 0.60
    ax_w = largura * 0.96
    ax_h = ax_w * dy / dx
    altura = ax_h + topo + rodape
    if altura > 9.5:
        raise ValueError(f"Altura da figura ({altura:.2f} pol) ultrapassa o limite de 9,5 pol.")

    fig = plt.figure(figsize=(largura, altura))
    ax = fig.add_axes([0.02, rodape / altura, 0.96, ax_h / altura])

    _desenhar_contornos_e_limite_mapa(
        ax, gdf_contornos_setores, gdf_limite_mun, zorder_contornos=1, zorder_limite=2
    )

    df_mor = gdf_setores[~gdf_setores["sem_moradores"]].copy()
    pts_rep = proximidade.pontos_representativos(df_mor)
    df_mor["_x_rep"] = pts_rep.x.to_numpy(dtype=float)
    df_mor["_y_rep"] = pts_rep.y.to_numpy(dtype=float)
    df_mor["_faixa_calc"] = proximidade.classificar_faixa(df_mor["dist_min_m"]).astype(str)

    df_ord = df_mor.sort_values(
        by=["pop_total", "CD_SETOR"], ascending=[False, True]
    ).reset_index(drop=True)

    pop_max = float(df_ord["pop_total"].max())
    raio_max_m = (config.FRACAO_DIAMETRO_MAX_CIRCULO_MAPA * dx) / 2.0
    pops_ord = df_ord["pop_total"].to_numpy(dtype=float)
    raios_ord = raio_proporcional(pops_ord, pop_max, raio_max_m)
    xs_ord = df_ord["_x_rep"].to_numpy(dtype=float)
    ys_ord = df_ord["_y_rep"].to_numpy(dtype=float)
    faixas_ord = df_ord["_faixa_calc"].tolist()

    mapa_cores = {
        "ate_400": config.RAMPA_FAIXAS_DISTANCIA[0],
        "400_800": config.RAMPA_FAIXAS_DISTANCIA[1],
        "acima_800": config.RAMPA_FAIXAS_DISTANCIA[2],
    }

    for x_c, y_c, r_c, fx in zip(xs_ord, ys_ord, raios_ord, faixas_ord):
        circ = mpl.patches.Circle(
            (float(x_c), float(y_c)),
            radius=float(r_c),
            facecolor=mapa_cores[fx],
            edgecolor="white",
            linewidth=0.35,
            alpha=1.0,
            zorder=3,
        )
        circ.set_gid("circulo_dado")
        ax.add_patch(circ)

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.xaxis.set_visible(False)
    ax.yaxis.set_visible(False)
    ax.xaxis.offsetText.set_visible(False)
    ax.yaxis.offsetText.set_visible(False)
    ax.axis("off")

    x_base = xlim[0] + 0.025 * dx

    ax.text(
        x_base,
        ylim[1] - 0.020 * dy,
        "Distância à praça ou parque mais próximo",
        ha="left",
        va="top",
        fontsize=8.2,
        color="#222222",
        zorder=4,
    )
    w_caixa = 0.120 * dx
    h_caixa = 0.018 * dy
    y_caixa = ylim[1] - 0.068 * dy
    _desenhar_chave_faixas_mapa(ax, x_base, y_caixa, w_caixa, h_caixa, dy)

    ax.text(
        x_base,
        ylim[1] - 0.118 * dy,
        "População do setor (pessoas)",
        ha="left",
        va="top",
        fontsize=8.2,
        color="#222222",
        zorder=4,
    )
    vals_chave = valores_chave_tamanho(pop_max)
    raios_chave = raio_proporcional(vals_chave, pop_max, raio_max_m)
    y_base_circ = ylim[1] - 0.175 * dy
    y_rot_chave = ylim[1] - 0.200 * dy
    x_circ_0 = x_base + 0.018 * dx
    passo_x_chave = 0.075 * dx

    for k, (val_k, r_k) in enumerate(zip(vals_chave, raios_chave)):
        x_k = x_circ_0 + k * passo_x_chave
        circ_k = mpl.patches.Circle(
            (float(x_k), float(y_base_circ + r_k)),
            radius=float(r_k),
            facecolor="none",
            edgecolor="#444444",
            linewidth=0.7,
            alpha=1.0,
            zorder=4,
        )
        circ_k.set_gid("circulo_chave")
        ax.add_patch(circ_k)
        ax.text(
            x_k,
            y_rot_chave,
            proximidade.formatar_numero_br(val_k, 0),
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#222222",
            zorder=4,
        )

    df_res = proximidade.resumo_faixas(
        df_mor, col_pop="pop_total", col_faixa="_faixa_calc"
    )
    linha_800 = df_res.loc[df_res["faixa"] == "acima_800"].iloc[0]
    n_acima_800 = int(linha_800["n_setores"])
    pop_acima_800 = int(linha_800["populacao"])
    n_setores_mor = len(df_mor)
    pop_total_mor = int(df_mor["pop_total"].sum())

    n_800_txt = proximidade.formatar_numero_br(n_acima_800, 0)
    pop_800_txt = proximidade.formatar_numero_br(pop_acima_800, 0)
    titulo = (
        f"{n_800_txt} setores, com {pop_800_txt} pessoas, ficam a mais de 800 m "
        "de uma praça ou parque mapeado no OSM"
    )
    titulo_fig = (
        f"{n_800_txt} setores, com {pop_800_txt} pessoas, ficam a mais de 800 m\n"
        "de uma praça ou parque mapeado no OSM"
    )
    subtitulo = (
        f"Base: {proximidade.formatar_numero_br(pop_total_mor, 0)} pessoas em "
        f"{proximidade.formatar_numero_br(n_setores_mor, 0)} setores urbanos com moradores"
    )

    y_titulo = 1.0 - 0.12 / altura
    dist_tit_sub_pol = (0.93 - 0.84) * 3.6
    espaco_linha_tit_pol = 1.2 * 9.8 / 72.0
    y_subtitulo = y_titulo - (espaco_linha_tit_pol + dist_tit_sub_pol) / altura

    fig.text(0.02, y_titulo, titulo_fig, ha="left", va="top", fontsize=9.8, color="#111111")
    fig.text(
        0.02,
        y_subtitulo,
        subtitulo,
        ha="left",
        va="top",
        fontsize=8.5,
        fontstyle="italic",
        color="#444444",
    )

    texto_nota = (
        "A área de cada círculo é proporcional à população do setor; "
        "setores sem moradores aparecem só com contorno.\n"
        "Distância em linha reta do setor à borda da praça ou parque mais próximo."
    )
    _desenhar_nota_e_rodape(fig, texto_nota, _rodape_proximidade_3_0(), altura=altura)

    _verificar_dados_mapa_circulos_3_0(ax, gdf_setores, gdf_contornos_setores, vals_chave)
    verificar_texto_figura(fig)

    coords = np.column_stack([xs_ord, ys_ord])
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    dist_mat = np.hypot(diff[:, :, 0], diff[:, :, 1])
    soma_raios = raios_ord[:, np.newaxis] + raios_ord[np.newaxis, :]
    encosta_mask = ((dist_mat < soma_raios) & (~np.eye(len(raios_ord), dtype=bool))).any(axis=1)

    n_encostam = int(encosta_mask.sum())
    pct_circulos_encostam = float(n_encostam / len(raios_ord) * 100.0)
    pop_encostam = int(pops_ord[encosta_mask].sum())
    pct_pop_encostam = float(pop_encostam / pops_ord.sum() * 100.0)

    diametro_pt = (2.0 * raios_ord / dx) * (ax_w * 72.0)
    n_menores_1pt = int((diametro_pt < 1.0).sum())

    medicoes = {
        "n_poligonos_contorno": len(gdf_contornos_setores),
        "n_encostam": n_encostam,
        "pct_circulos_encostam": pct_circulos_encostam,
        "pop_encostam": pop_encostam,
        "pct_pop_encostam": pct_pop_encostam,
        "n_menores_1pt": n_menores_1pt,
        "raio_max_m": float(raio_max_m),
        "valores_chave": vals_chave,
    }

    return fig, titulo, medicoes




def _verificar_dados_mapa_territorio_3_0(
    ax: Axes,
    gdf_setores: gpd.GeoDataFrame,
    dict_cobertura: dict[str, proximidade.ZonaCobertura],
    gdf_contornos_setores: gpd.GeoDataFrame,
) -> None:
    """Verifica silenciosamente a integridade dos dados territoriais e do mapa de faixas."""
    area_ref = gdf_setores.union_all()
    area_ref_m2 = float(area_ref.area)
    if area_ref_m2 <= 0.0:
        raise ValueError("A área de referência urbana deve ser estritamente maior que zero.")

    tol_m2 = 1.0
    g_400 = dict_cobertura["ate_400"].geometria
    g_800 = dict_cobertura["400_800"].geometria
    g_acima = dict_cobertura["acima_800"].geometria

    a_400 = float(dict_cobertura["ate_400"].area_m2)
    a_800 = float(dict_cobertura["400_800"].area_m2)
    a_acima = float(dict_cobertura["acima_800"].area_m2)
    soma_areas = a_400 + a_800 + a_acima

    if abs(soma_areas - area_ref_m2) > tol_m2:
        raise ValueError(
            f"Soma das faixas ({soma_areas:.2f} m²) diverge da área urbana ({area_ref_m2:.2f} m²)."
        )

    tol_intersecao_m2 = 1e-3
    if g_400.intersection(g_800).area > tol_intersecao_m2:
        raise ValueError("Sobreposição detectada entre as faixas até 400 m e 400-800 m.")
    if g_400.intersection(g_acima).area > tol_intersecao_m2:
        raise ValueError("Sobreposição detectada entre as faixas até 400 m e acima de 800 m.")
    if g_800.intersection(g_acima).area > tol_intersecao_m2:
        raise ValueError("Sobreposição detectada entre as faixas 400-800 m e acima de 800 m.")

    caixas_chave = [
        p
        for p in ax.patches
        if isinstance(p, mpl.patches.Rectangle) and p.get_gid() == "caixa_chave"
    ]
    if len(caixas_chave) != 3:
        raise ValueError("A chave de faixas deve conter exatamente 3 caixas.")
    for i, c in enumerate(caixas_chave):
        cor_esp = mpl.colors.to_rgba(config.RAMPA_FAIXAS_DISTANCIA[i], alpha=1.0)
        if not np.allclose(c.get_facecolor(), cor_esp, atol=1e-4):
            raise ValueError(f"Cor da caixa {i} da chave diverge de RAMPA_FAIXAS_DISTANCIA.")

    paths_contornos = [
        c for c in ax.collections if len(c.get_paths()) == len(gdf_contornos_setores)
    ]
    if not paths_contornos:
        raise ValueError(
            f"Número de contornos desenhados diverge do total da malha "
            f"({len(gdf_contornos_setores)})."
        )


def plotar_mapa_territorio_3_0(
    gdf_setores: gpd.GeoDataFrame,
    gdf_espacos: gpd.GeoDataFrame,
    dict_cobertura: dict[str, proximidade.ZonaCobertura] | None = None,
    gdf_contornos_setores: gpd.GeoDataFrame | None = None,
    gdf_limite_mun: gpd.GeoDataFrame | None = None,
) -> tuple[Figure, str, dict[str, Any]]:
    """Desenha mapa de partição territorial urbana por faixas de distância."""
    aplicar_estilo_tufte()

    if gdf_contornos_setores is None:
        caminho_malha_raw = config.RAW_DIR / config.IBGE_MALHA_PB_FILENAME
        if caminho_malha_raw.exists():
            gdf_raw = gpd.read_file(caminho_malha_raw)
            gdf_contornos_setores = gdf_raw[
                gdf_raw["CD_MUN"].astype(str).str.startswith(config.CD_MUN_JP)
            ].to_crs(gdf_setores.crs)
        else:
            gdf_contornos_setores = gdf_setores

    if gdf_limite_mun is None:
        gdf_limite_mun = gpd.GeoDataFrame(
            geometry=[gdf_contornos_setores.union_all()], crs=gdf_setores.crs
        )

    minx, miny, maxx, maxy = gdf_limite_mun.total_bounds
    margem = 0.01 * max(maxx - minx, maxy - miny)
    xlim = (minx - margem, maxx + margem)
    ylim = (miny - margem, maxy + margem)
    dx, dy = xlim[1] - xlim[0], ylim[1] - ylim[0]

    largura = config.FIG_LARGURA_COLUNA_IN
    topo, rodape = 0.82, 0.60
    ax_w = largura * 0.96
    ax_h = ax_w * dy / dx
    altura = ax_h + topo + rodape
    if altura > 9.5:
        raise ValueError(f"Altura da figura ({altura:.2f} pol) ultrapassa o limite de 9,5 pol.")

    fig = plt.figure(figsize=(largura, altura))
    ax = fig.add_axes([0.02, rodape / altura, 0.96, ax_h / altura])

    area_urbana = gdf_setores.union_all()
    if dict_cobertura is None:
        dict_cobertura = proximidade.cobertura_territorial(
            gdf_espacos, limiares=config.LIMIARES_DISTANCIA_M, area_referencia=area_urbana
        )

    gdf_zonas = gpd.GeoDataFrame(
        {
            "faixa": ["ate_400", "400_800", "acima_800"],
            "cor": list(config.RAMPA_FAIXAS_DISTANCIA),
        },
        geometry=[
            dict_cobertura["ate_400"].geometria,
            dict_cobertura["400_800"].geometria,
            dict_cobertura["acima_800"].geometria,
        ],
        crs=gdf_setores.crs,
    )
    gdf_zonas.plot(
        ax=ax,
        color=gdf_zonas["cor"],
        edgecolor="none",
        linewidth=0,
        zorder=1,
    )

    _desenhar_contornos_e_limite_mapa(
        ax, gdf_contornos_setores, gdf_limite_mun, zorder_contornos=2, zorder_limite=3
    )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.xaxis.set_visible(False)
    ax.yaxis.set_visible(False)
    ax.xaxis.offsetText.set_visible(False)
    ax.yaxis.offsetText.set_visible(False)
    ax.axis("off")

    x_base = xlim[0] + 0.025 * dx
    ax.text(
        x_base,
        ylim[1] - 0.020 * dy,
        "Distância à praça ou parque mais próximo",
        ha="left",
        va="top",
        fontsize=8.2,
        color="#222222",
        zorder=4,
    )
    w_caixa = 0.120 * dx
    h_caixa = 0.018 * dy
    y_caixa = ylim[1] - 0.068 * dy
    _desenhar_chave_faixas_mapa(ax, x_base, y_caixa, w_caixa, h_caixa, dy)

    area_total_m2 = float(area_urbana.area)
    area_ate_400_m2 = float(dict_cobertura["ate_400"].area_m2)
    area_400_800_m2 = float(dict_cobertura["400_800"].area_m2)
    area_acima_800_m2 = float(dict_cobertura["acima_800"].area_m2)

    pct_ate_400 = (area_ate_400_m2 / area_total_m2) * 100.0
    pct_400_800 = (area_400_800_m2 / area_total_m2) * 100.0
    pct_acima_800 = (area_acima_800_m2 / area_total_m2) * 100.0

    area_total_km2 = area_total_m2 / 1e6
    area_ate_400_km2 = area_ate_400_m2 / 1e6
    area_400_800_km2 = area_400_800_m2 / 1e6
    area_acima_800_km2 = area_acima_800_m2 / 1e6

    p1_txt = proximidade.formatar_numero_br(pct_ate_400, 2)
    p2_txt = proximidade.formatar_numero_br(pct_400_800, 2)
    p3_txt = proximidade.formatar_numero_br(pct_acima_800, 2)

    titulo = (
        f"{p1_txt}% do território urbano fica a até 400 m, {p2_txt}% entre 400 e 800 m "
        f"e {p3_txt}% a mais de 800 m de uma praça ou parque mapeado no OSM"
    )
    titulo_fig = (
        f"{p1_txt}% do território urbano fica a até 400 m, {p2_txt}% entre 400 e 800 m\n"
        f"e {p3_txt}% a mais de 800 m de uma praça ou parque mapeado no OSM"
    )
    area_total_km2_txt = proximidade.formatar_numero_br(area_total_km2, 2)
    n_setores_txt = proximidade.formatar_numero_br(len(gdf_setores), 0)
    subtitulo = f"Base: {area_total_km2_txt} km² em {n_setores_txt} setores urbanos"

    y_titulo = 1.0 - 0.12 / altura
    dist_tit_sub_pol = (0.93 - 0.84) * 3.6
    espaco_linha_tit_pol = 1.2 * 9.8 / 72.0
    y_subtitulo = y_titulo - (espaco_linha_tit_pol + dist_tit_sub_pol) / altura

    fig.text(0.02, y_titulo, titulo_fig, ha="left", va="top", fontsize=9.8, color="#111111")
    fig.text(
        0.02,
        y_subtitulo,
        subtitulo,
        ha="left",
        va="top",
        fontsize=8.5,
        fontstyle="italic",
        color="#444444",
    )

    texto_nota = (
        "A área de cada cor representa o território urbano e não a população residente.\n"
        "Distância em linha reta à borda da praça ou parque mais próximo."
    )
    _desenhar_nota_e_rodape(fig, texto_nota, _rodape_territorio_3_0(), altura=altura)

    _verificar_dados_mapa_territorio_3_0(ax, gdf_setores, dict_cobertura, gdf_contornos_setores)
    verificar_texto_figura(fig)

    medicoes = {
        "n_poligonos_contorno": len(gdf_contornos_setores),
        "area_total_km2": area_total_km2,
        "areas_km2": {
            "ate_400": area_ate_400_km2,
            "400_800": area_400_800_km2,
            "acima_800": area_acima_800_km2,
        },
        "pcts": {
            "ate_400": pct_ate_400,
            "400_800": pct_400_800,
            "acima_800": pct_acima_800,
        },
    }

    return fig, titulo, medicoes


_ORDEM_GRUPOS_SLOPE: tuple[str, ...] = (
    "0–14 anos",
    "60+ anos",
    "FCU",
    "Demais setores urbanos",
)
_COR_LINHA_SECUNDARIA = "#9E9E9E"
_TERMOS_PROIBIDOS_FIGURA: tuple[str, ...] = (
    "área verde",
    "desassistência",
    "severidade",
    "crítico",
    "acessibilidade",
)


def _nome_grupo_exibicao(recorte: str) -> str:
    if recorte == "FCU":
        return "Favelas e Comunidades Urbanas"
    return recorte


def _extrair_dados_grupos_limiares(df_recortes: pd.DataFrame) -> pd.DataFrame:
    df_sem_total = df_recortes[df_recortes["recorte"] != "Total"]
    if len(df_sem_total) != len(_ORDEM_GRUPOS_SLOPE):
        raise AssertionError("A tabela deve conter exatamente os quatro grupos do gráfico.")
    sub = df_sem_total[df_sem_total["recorte"].isin(_ORDEM_GRUPOS_SLOPE)].copy()
    if len(sub) != len(_ORDEM_GRUPOS_SLOPE) or sub["recorte"].nunique() != len(_ORDEM_GRUPOS_SLOPE):
        raise AssertionError("Grupos ausentes ou duplicados na tabela de entrada.")

    mapa_ordem = {nome: idx for idx, nome in enumerate(_ORDEM_GRUPOS_SLOPE)}
    sub["_ord"] = sub["recorte"].map(mapa_ordem)
    sub = sub.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)

    for limiar_m in (400, 800):
        col_pop = f"pop_acima_{limiar_m}"
        col_pct = f"pct_acima_{limiar_m}"
        pct_calc = 100.0 * sub[col_pop].astype(float) / sub["pop_base"].astype(float)
        if (pct_calc < 0.0).any() or (pct_calc > 60.0).any():
            raise AssertionError("Percentual recalculado fora do intervalo de 0 a 60 no eixo.")
        if (sub[col_pct].astype(float) > 60.0).any():
            raise AssertionError("Percentual informado na tabela ultrapassa 60 no eixo.")
        if ((sub[col_pct].astype(float) - pct_calc).abs() > 1e-6).any():
            raise AssertionError(f"Percentual de {limiar_m} m difere da razão recalculada.")
        sub[f"_pct_calc_{limiar_m}"] = pct_calc

    linha_fcu = sub[sub["recorte"] == "FCU"].iloc[0]
    linha_dem = sub[sub["recorte"] == "Demais setores urbanos"].iloc[0]
    inversao_400 = float(linha_fcu["_pct_calc_400"]) > float(linha_dem["_pct_calc_400"])
    inversao_800 = float(linha_fcu["_pct_calc_800"]) < float(linha_dem["_pct_calc_800"])
    if not (inversao_400 and inversao_800):
        raise AssertionError("Os dados não apresentam a inversão da FCU entre 400 m e 800 m.")

    return sub


def _afastar_rotulos_verticais(
    valores: Sequence[float],
    min_gap: float = 3.0,
    limite_inf: float = 0.0,
    limite_sup: float = 60.0,
) -> list[float]:
    ordem = sorted(range(len(valores)), key=lambda i: (float(valores[i]), i))
    # Agrupamento por blocos colidentes preserva a ordem vertical sem mover pontos isolados.
    blocos: list[list[int]] = []
    for idx in ordem:
        blocos.append([idx])
        while len(blocos) >= 2:
            b_ant = blocos[-2]
            b_atu = blocos[-1]
            media_ant = sum(float(valores[i]) for i in b_ant) / len(b_ant)
            fim_ant = media_ant + 0.5 * (len(b_ant) - 1) * min_gap
            media_atu = sum(float(valores[i]) for i in b_atu) / len(b_atu)
            ini_atu = media_atu - 0.5 * (len(b_atu) - 1) * min_gap
            if fim_ant + min_gap <= ini_atu + 1e-9:
                break
            blocos[-2] = b_ant + b_atu
            blocos.pop()

    pos_ord: list[float] = []
    for b in blocos:
        media = sum(float(valores[i]) for i in b) / len(b)
        ini = media - 0.5 * (len(b) - 1) * min_gap
        for k in range(len(b)):
            pos_ord.append(ini + k * min_gap)

    if pos_ord and pos_ord[0] < limite_inf:
        pos_ord[0] = limite_inf
        for k in range(1, len(pos_ord)):
            if pos_ord[k] < pos_ord[k - 1] + min_gap:
                pos_ord[k] = pos_ord[k - 1] + min_gap

    if pos_ord and pos_ord[-1] > limite_sup:
        pos_ord[-1] = limite_sup
        for k in range(len(pos_ord) - 2, -1, -1):
            if pos_ord[k] > pos_ord[k + 1] - min_gap:
                pos_ord[k] = pos_ord[k + 1] - min_gap

    resultado = [0.0] * len(valores)
    for idx_ord, idx_orig in enumerate(ordem):
        resultado[idx_orig] = pos_ord[idx_ord]
    return resultado


def verificar_dados_slopegraph_grupos_limiares(
    ax: Axes,
    df_recortes: pd.DataFrame,
) -> None:
    """Recalcula percentuais e levanta erro se ponto, rótulo, margem ou título divergir."""
    df_esp = _extrair_dados_grupos_limiares(df_recortes)
    fig = ax.figure
    if fig.canvas is None:
        FigureCanvasAgg(fig)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bbox_fig = fig.bbox

    ymin, ymax = ax.get_ylim()
    max_val = max(
        float(df_esp["_pct_calc_400"].max()),
        float(df_esp["_pct_calc_800"].max()),
    )
    if float(ymin) > 0.0 or float(ymax) < 60.0 or max_val > 60.0 or max_val > float(ymax):
        raise AssertionError("O eixo vertical não comporta a faixa de 0 a 60 ou corta dados.")

    ticks_y = [int(round(float(t))) for t in ax.get_yticks()]
    if ticks_y != [0, 10, 20, 30, 40, 50, 60]:
        raise AssertionError("Os ticks do eixo vertical devem ser de 0 a 60 a cada 10.")

    if len(ax.lines) != 4:
        raise AssertionError("Devem existir exatamente quatro linhas de grupos no gráfico.")

    cores_rampa = {c.upper() for c in config.RAMPA_FAIXAS_DISTANCIA}
    x_400_ref: float | None = None
    x_800_ref: float | None = None
    lws: dict[str, float] = {}
    mss: dict[str, float] = {}
    zords: dict[str, float] = {}

    for i, row in df_esp.iterrows():
        rec = str(row["recorte"])
        pct_400 = float(row["_pct_calc_400"])
        pct_800 = float(row["_pct_calc_800"])
        linha = ax.lines[i]
        xdata = [float(v) for v in linha.get_xdata()]
        ydata = [float(v) for v in linha.get_ydata()]
        if len(xdata) != 2 or len(ydata) != 2:
            raise AssertionError("Cada linha deve ligar exatamente dois pontos.")
        if x_400_ref is None or x_800_ref is None:
            x_400_ref, x_800_ref = xdata[0], xdata[1]
            if not (x_400_ref < x_800_ref):
                raise AssertionError("Coluna de 400 m deve estar à esquerda da de 800 m.")
        elif abs(xdata[0] - x_400_ref) > 1e-6 or abs(xdata[1] - x_800_ref) > 1e-6:
            raise AssertionError("Pontos das linhas desalinhados nas colunas verticais.")

        if abs(ydata[0] - pct_400) > 1e-6 or abs(ydata[1] - pct_800) > 1e-6:
            raise AssertionError("Altura de ponto na linha difere do percentual recalculado.")

        cor_hex = mpl.colors.to_hex(linha.get_color()).upper()
        if cor_hex in cores_rampa:
            raise AssertionError("Cor da linha não pode pertencer à rampa de faixas de distância.")
        if rec == "FCU" and cor_hex != config.COR_BARRA_LIMIAR.upper():
            raise AssertionError("Linha da FCU deve usar a cor de destaque do limiar.")
        if (
            rec == "Demais setores urbanos"
            and cor_hex != config.COR_DEMAIS_SETORES_URBANOS.upper()
        ):
            raise AssertionError("Linha de demais setores urbanos deve usar sua cor de destaque.")
        lws[rec] = float(linha.get_linewidth())
        mss[rec] = float(linha.get_markersize())
        zords[rec] = float(linha.get_zorder())

    if (
        abs(lws["FCU"] - lws["Demais setores urbanos"]) > 1e-6
        or abs(mss["FCU"] - mss["Demais setores urbanos"]) > 1e-6
    ):
        raise AssertionError("FCU e demais setores urbanos devem ter mesma espessura e marcador.")
    for rec_sec in ("0–14 anos", "60+ anos"):
        if (
            lws["FCU"] <= lws[rec_sec]
            or mss["FCU"] <= mss[rec_sec]
            or zords["FCU"] <= zords[rec_sec]
            or zords["Demais setores urbanos"] <= zords[rec_sec]
        ):
            raise AssertionError("Linhas de destaque devem ser maiores e ficar sobre as cinzas.")

    ref_x_400 = 0.0 if x_400_ref is None else x_400_ref
    ref_x_800 = 1.2 if x_800_ref is None else x_800_ref
    txts_400 = [
        t
        for t in ax.texts
        if float(t.get_position()[1]) <= 60.0 and float(t.get_position()[0]) < ref_x_400
    ]
    txts_800 = [
        t
        for t in ax.texts
        if float(t.get_position()[1]) <= 60.0 and float(t.get_position()[0]) > ref_x_800
    ]
    if len(txts_400) != 4 or len(txts_800) != 4:
        raise AssertionError("Devem existir quatro rótulos diretos em cada coluna.")

    margem_min_px = 0.15 * float(fig.dpi)
    for col_pct_calc, txts_col in (("_pct_calc_400", txts_400), ("_pct_calc_800", txts_800)):
        mapa_txt_obj: dict[str, mpl.text.Text] = {}
        for _, row in df_esp.iterrows():
            rec = str(row["recorte"])
            nome_exib = _nome_grupo_exibicao(rec)
            pct_val = float(row[col_pct_calc])
            esperado = f"{nome_exib} {_fmt_pct(pct_val, 1)}"
            correspondentes = [t for t in txts_col if t.get_text() == esperado]
            if len(correspondentes) != 1:
                raise AssertionError(f"Rótulo esperado ausente ou incorreto: '{esperado}'.")
            t_obj = correspondentes[0]
            bb = t_obj.get_window_extent(renderer=renderer)
            if (
                bb.x0 - bbox_fig.x0 < margem_min_px - 1e-4
                or bbox_fig.x1 - bb.x1 < margem_min_px - 1e-4
                or bb.y0 - bbox_fig.y0 < margem_min_px - 1e-4
                or bbox_fig.y1 - bb.y1 < margem_min_px - 1e-4
            ):
                raise AssertionError("Rótulo a menos de 0,15 pol da borda da figura.")
            mapa_txt_obj[rec] = t_obj

        ordem_val = sorted(
            range(len(df_esp)),
            key=lambda idx: (float(df_esp.loc[idx, col_pct_calc]), idx),
        )
        txts_ord = [mapa_txt_obj[str(df_esp.loc[idx, "recorte"])] for idx in ordem_val]
        for k in range(len(txts_ord) - 1):
            t_a, t_b = txts_ord[k], txts_ord[k + 1]
            y_a = float(t_a.get_position()[1])
            y_b = float(t_b.get_position()[1])
            if not (y_a < y_b):
                raise AssertionError("A ordem vertical dos rótulos não preserva a ordem dos dados.")
            bb_a = t_a.get_window_extent(renderer=renderer)
            bb_b = t_b.get_window_extent(renderer=renderer)
            h_linha_px = max(
                bb_a.height,
                bb_b.height,
                (float(t_a.get_fontsize()) / 72.0) * float(fig.dpi),
            )
            y_a_px = float(ax.transData.transform(t_a.get_position())[1])
            y_b_px = float(ax.transData.transform(t_b.get_position())[1])
            if y_b_px - y_a_px < 1.4 * h_linha_px - 1e-4:
                raise AssertionError(
                    "Distância vertical entre rótulos menor que 1,4 vez a altura da linha."
                )

    for col_art in list(ax.collections)[1:]:
        for seg in col_art.get_segments():
            x0, y0 = float(seg[0][0]), float(seg[0][1])
            x1, y1 = float(seg[1][0]), float(seg[1][1])
            eh_col_400 = x0 < ref_x_400
            txts_col = txts_400 if eh_col_400 else txts_800
            col_pct = "_pct_calc_400" if eh_col_400 else "_pct_calc_800"
            vals_col = [float(v) for v in df_esp[col_pct]]
            y_min_s, y_max_s = min(y0, y1), max(y0, y1)
            p0_px = ax.transData.transform((x0, y0))
            p1_px = ax.transData.transform((x1, y1))
            bb_seg = mpl.transforms.Bbox.from_extents(
                min(float(p0_px[0]), float(p1_px[0])),
                min(float(p0_px[1]), float(p1_px[1])),
                max(float(p0_px[0]), float(p1_px[0])),
                max(float(p0_px[1]), float(p1_px[1])),
            )
            for t_outro in txts_col:
                y_outro = float(t_outro.get_position()[1])
                if abs(y_outro - y1) > 1e-6:
                    if y_min_s - 1e-6 <= y_outro <= y_max_s + 1e-6 or bb_seg.overlaps(
                        t_outro.get_window_extent(renderer=renderer)
                    ):
                        raise AssertionError("Traço de rótulo cruza outro rótulo.")
            for v_outro in vals_col:
                if abs(v_outro - y0) > 1e-6 and y_min_s - 1e-6 <= v_outro <= y_max_s + 1e-6:
                    raise AssertionError("Traço de rótulo cruza o marcador de outra linha.")

    if fig.texts:
        linha_fcu = df_esp[df_esp["recorte"] == "FCU"].iloc[0]
        linha_dem = df_esp[df_esp["recorte"] == "Demais setores urbanos"].iloc[0]
        x_str = proximidade.formatar_numero_br(float(linha_fcu["_pct_calc_400"]), 1)
        y_str = proximidade.formatar_numero_br(float(linha_dem["_pct_calc_400"]), 1)
        z_str = proximidade.formatar_numero_br(float(linha_fcu["_pct_calc_800"]), 1)
        w_str = proximidade.formatar_numero_br(float(linha_dem["_pct_calc_800"]), 1)
        titulo_esp = (
            "Nas Favelas e Comunidades Urbanas, mais gente vive acima de 400 m "
            f"({x_str}% contra {y_str}% nos demais setores urbanos), "
            f"mas menos acima de 800 m ({z_str}% contra {w_str}%)"
        )
        titulo_obj = max(fig.texts, key=lambda t: float(t.get_position()[1]))
        txt_tit_norm = " ".join(titulo_obj.get_text().splitlines())
        if txt_tit_norm != titulo_esp:
            raise AssertionError("O título da figura difere do enunciado calculado pelos dados.")

        rodape_obj = min(fig.texts, key=lambda t: float(t.get_position()[1]))
        cods_vars = (config.COL_POP_MALHA, *config.COLS_IDADE_0_14, *config.COLS_IDADE_60_MAIS)
        for t in fig.findobj(mpl.text.Text):
            if t.get_visible():
                conteudo = t.get_text()
                conteudo_lower = conteudo.lower()
                for termo in _TERMOS_PROIBIDOS_FIGURA:
                    if termo in conteudo_lower:
                        raise AssertionError(f"Termo proibido na figura: '{termo}'.")
                if t is not rodape_obj:
                    for cod in cods_vars:
                        if cod in conteudo:
                            raise AssertionError(f"Código de variável '{cod}' fora do rodapé.")


def plotar_slopegraph_grupos_limiares(
    df_recortes: pd.DataFrame,
) -> tuple[Figure, str]:
    """Desenha slopegraph de quatro grupos entre 400 m e 800 m e retorna (figura, título)."""
    aplicar_estilo_tufte()
    df_ord = _extrair_dados_grupos_limiares(df_recortes)

    linha_fcu = df_ord[df_ord["recorte"] == "FCU"].iloc[0]
    linha_dem = df_ord[df_ord["recorte"] == "Demais setores urbanos"].iloc[0]
    x_str = proximidade.formatar_numero_br(float(linha_fcu["_pct_calc_400"]), 1)
    y_str = proximidade.formatar_numero_br(float(linha_dem["_pct_calc_400"]), 1)
    z_str = proximidade.formatar_numero_br(float(linha_fcu["_pct_calc_800"]), 1)
    w_str = proximidade.formatar_numero_br(float(linha_dem["_pct_calc_800"]), 1)

    titulo = (
        "Nas Favelas e Comunidades Urbanas, mais gente vive acima de 400 m "
        f"({x_str}% contra {y_str}% nos demais setores urbanos), "
        f"mas menos acima de 800 m ({z_str}% contra {w_str}%)"
    )
    titulo_fig = (
        "Nas Favelas e Comunidades Urbanas, mais gente vive acima de 400 m\n"
        f"({x_str}% contra {y_str}% nos demais setores urbanos),\n"
        f"mas menos acima de 800 m ({z_str}% contra {w_str}%)"
    )
    subtitulo = "Base: pessoas do grupo em setores urbanos com moradores e dado válido"

    altura = 6.4
    fig, ax = plt.subplots(figsize=(config.FIG_LARGURA_COLUNA_IN, altura))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.79, bottom=0.10)

    x_400 = 0.0
    x_800 = 1.20
    guias = mpl.collections.LineCollection(
        [[(x_400, 0.0), (x_400, 60.0)], [(x_800, 0.0), (x_800, 60.0)]],
        colors="#DDDDDD",
        linewidths=0.6,
        zorder=1,
    )
    ax.add_collection(guias)

    vals_400 = [float(v) for v in df_ord["_pct_calc_400"]]
    vals_800 = [float(v) for v in df_ord["_pct_calc_800"]]
    y_rot_400 = _afastar_rotulos_verticais(vals_400, min_gap=3.0)
    y_rot_800 = _afastar_rotulos_verticais(vals_800, min_gap=3.0)

    segmentos_tracos: list[list[tuple[float, float]]] = []
    cores_tracos: list[str] = []

    for i, row in df_ord.iterrows():
        rec = str(row["recorte"])
        nome_exib = _nome_grupo_exibicao(rec)
        v400 = vals_400[i]
        v800 = vals_800[i]
        yr400 = y_rot_400[i]
        yr800 = y_rot_800[i]

        if rec == "FCU":
            cor_linha = config.COR_BARRA_LIMIAR
            cor_texto = config.COR_BARRA_LIMIAR
            lw = 2.4
            ms = 5.0
            zord = 5
        elif rec == "Demais setores urbanos":
            cor_linha = config.COR_DEMAIS_SETORES_URBANOS
            cor_texto = config.COR_DEMAIS_SETORES_URBANOS
            lw = 2.4
            ms = 5.0
            zord = 4
        else:
            cor_linha = _COR_LINHA_SECUNDARIA
            cor_texto = "#555555"
            lw = 1.0
            ms = 3.6
            zord = 3

        ax.plot(
            [x_400, x_800],
            [v400, v800],
            color=cor_linha,
            linewidth=lw,
            marker="o",
            markersize=ms,
            zorder=zord,
        )

        if abs(yr400 - v400) > 1e-6:
            segmentos_tracos.append([(x_400 - 0.02, v400), (x_400 - 0.08, yr400)])
            cores_tracos.append(cor_linha)
        if abs(yr800 - v800) > 1e-6:
            segmentos_tracos.append([(x_800 + 0.02, v800), (x_800 + 0.08, yr800)])
            cores_tracos.append(cor_linha)

        ax.text(
            x_400 - 0.10,
            yr400,
            f"{nome_exib} {_fmt_pct(v400, 1)}",
            ha="right",
            va="center",
            fontsize=8.0,
            color=cor_texto,
            zorder=zord,
        )
        ax.text(
            x_800 + 0.10,
            yr800,
            f"{nome_exib} {_fmt_pct(v800, 1)}",
            ha="left",
            va="center",
            fontsize=8.0,
            color=cor_texto,
            zorder=zord,
        )

    if segmentos_tracos:
        colecao_tracos = mpl.collections.LineCollection(
            segmentos_tracos,
            colors=cores_tracos,
            linewidths=0.6,
            zorder=2,
        )
        ax.add_collection(colecao_tracos)

    ax.text(
        x_400,
        61.5,
        "Acima de 400 m, em linha reta,\nde uma praça ou parque\nmapeado no OpenStreetMap",
        ha="center",
        va="bottom",
        fontsize=8.0,
        color="#333333",
        clip_on=False,
    )
    ax.text(
        x_800,
        61.5,
        "Acima de 800 m, em linha reta,\nde uma praça ou parque\nmapeado no OpenStreetMap",
        ha="center",
        va="bottom",
        fontsize=8.0,
        color="#333333",
        clip_on=False,
    )

    ticks_y = [0, 10, 20, 30, 40, 50, 60]
    ax.set_xlim(-1.45, 2.65)
    ax.set_ylim(-2.0, 62.0)
    ax.set_xticks([])
    ax.set_yticks(ticks_y)
    ax.set_yticklabels([f"{t}%" for t in ticks_y], fontsize=8.0, color="#444444")
    ax.tick_params(axis="y", length=3, width=0.6, color="#666666", pad=4)

    aplicar_range_frame(ax, x_bounds=None, y_bounds=(0.0, 60.0))
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_linewidth(0.6)
    ax.spines["left"].set_color("#666666")

    fig.canvas.draw()

    fig.text(0.026, 0.972, titulo_fig, ha="left", va="top", fontsize=9.5, color="#111111")
    fig.text(
        0.026,
        0.892,
        subtitulo,
        ha="left",
        va="top",
        fontsize=8.5,
        fontstyle="italic",
        color="#444444",
    )

    texto_nota = (
        "Cada percentual vale para o grupo indicado, não para a cidade toda. "
        "Uma criança que mora numa favela está nos dois grupos."
    )
    faixa_0_14 = f"{config.COLS_IDADE_0_14[0]}–{config.COLS_IDADE_0_14[-1][-2:]}"
    faixa_60 = f"{config.COLS_IDADE_60_MAIS[0]}–{config.COLS_IDADE_60_MAIS[-1][-2:]}"
    texto_rodape = (
        f"Fonte: IBGE, Censo 2022 ({config.COL_POP_MALHA}, {faixa_0_14}, {faixa_60}); "
        f"OSM, {config.OSM_SNAPSHOT[:10]}."
    )
    _desenhar_nota_e_rodape(
        fig,
        texto_nota,
        texto_rodape,
        altura=altura,
        y_rodape_pol=0.16,
        x=0.026,
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    nota_obj = next(t for t in fig.texts if t.get_text() == texto_nota)
    if nota_obj.get_window_extent(renderer=renderer).x1 > fig.bbox.x1 - 0.15 * float(fig.dpi):
        nota_obj.set_text(
            "Cada percentual vale para o grupo indicado, não para a cidade toda.\n"
            "Uma criança que mora numa favela está nos dois grupos."
        )

    verificar_dados_slopegraph_grupos_limiares(ax, df_recortes)
    verificar_texto_figura(fig)
    return fig, titulo


def _extrair_dados_ranking_bairros(
    df_bairros: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    for col in ("NM_BAIRRO", "pop_base", "pop_acima_800"):
        if col not in df_bairros.columns:
            raise ValueError(f"Coluna obrigatória ausente: '{col}'.")
    if df_bairros.empty:
        raise ValueError("A tabela de bairros está vazia.")
    if (df_bairros["pop_base"].astype(int) <= 0).any():
        raise ValueError("Todos os bairros da base devem ter população positiva.")

    df_pos = df_bairros.loc[df_bairros["pop_acima_800"].astype(int) > 0].copy()
    if df_pos.empty:
        raise ValueError("Nenhum bairro com população acima de 800 m maior que zero.")
    if not df_pos["NM_BAIRRO"].astype(str).is_unique:
        raise ValueError("Há nome de bairro repetido entre os desenhados.")

    df_pos = df_pos.sort_values(
        by=["pop_acima_800", "pop_base", "NM_BAIRRO"],
        ascending=[False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)

    pct_calc = (
        100.0 * df_pos["pop_acima_800"].astype(float) / df_pos["pop_base"].astype(float)
    )
    if "pct_acima_800" in df_pos.columns:
        if ((df_pos["pct_acima_800"].astype(float) - pct_calc).abs() > 1e-6).any():
            raise ValueError("Percentual do bairro difere da razão recalculada.")
    df_pos["_pct_calc_800"] = pct_calc
    k_sem = len(df_bairros) - len(df_pos)
    return df_pos, k_sem


def _eixo_ranking_bairros_regras(max_valor: float) -> tuple[list[int], float, float]:
    # Margem de 18% garante que o último tick redondo comporte a maior barra e seu rótulo.
    limite_necessario = float(max_valor) * 1.18
    potencia = 10 ** int(math.floor(math.log10(max(limite_necessario / 5.0, 1.0))))
    passo = potencia
    for fator in (1, 2, 5, 10):
        candidato = fator * potencia
        if math.ceil(limite_necessario / candidato) <= 6:
            passo = candidato
            break
    ultimo_tick = int(math.ceil(limite_necessario / passo) * passo)
    ticks_x = list(range(0, ultimo_tick + 1, passo))
    offset_val = float(ultimo_tick) * 0.018
    return ticks_x, float(ultimo_tick), offset_val


def formatar_percentual_bairro(pct: float) -> str:
    """Formata percentual com uma casa decimal em pt-BR, usando '<0,1%' para positivos menores."""
    txt = proximidade.formatar_numero_br(pct, 1)
    if pct > 0.0 and txt == "0,0":
        return "<0,1%"
    return f"{txt}%"


def verificar_dados_ranking_bairros_acima_800(
    ax: Axes,
    df_bairros: pd.DataFrame,
    pop_acima_800_total: int | None = None,
) -> None:
    """Recalcula métricas por bairro e levanta ValueError se barra, cor ou texto divergir."""
    df_pos, k_sem = _extrair_dados_ranking_bairros(df_bairros)
    fig = ax.figure
    if fig.canvas is None:
        FigureCanvasAgg(fig)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    barras = list(ax.patches)
    if len(barras) != len(df_pos):
        raise ValueError("O número de barras difere do total de bairros acima de 800 m.")
    if not all(abs(float(b.get_x())) <= 1e-9 for b in barras):
        raise ValueError("Todas as barras devem partir de zero.")

    centros_y = [float(b.get_y() + b.get_height() / 2.0) for b in barras]
    if not all(centros_y[i] > centros_y[i + 1] for i in range(len(centros_y) - 1)):
        raise ValueError("As barras devem estar ordenadas de cima para baixo.")

    larguras = [int(round(float(b.get_width()))) for b in barras]
    if not all(larguras[i] >= larguras[i + 1] for i in range(len(larguras) - 1)):
        raise ValueError("As barras devem estar em ordem decrescente.")

    pops_esp = [int(v) for v in df_pos["pop_acima_800"]]
    if larguras != pops_esp:
        raise ValueError("O comprimento das barras difere da população acima de 800 m.")

    soma_barras = sum(larguras)
    soma_df = int(df_bairros["pop_acima_800"].sum())
    if soma_barras != soma_df:
        raise ValueError("A soma das barras difere da soma da tabela de bairros.")
    if pop_acima_800_total is not None and soma_barras != int(pop_acima_800_total):
        raise ValueError("A soma das barras difere da população acima de 800 m do recorte total.")

    nomes_y = [t.get_text() for t in ax.get_yticklabels()]
    nomes_esp = [str(v) for v in df_pos["NM_BAIRRO"]]
    if nomes_y != nomes_esp:
        raise ValueError("Os rótulos dos bairros não correspondem à ordem esperada.")
    nomes_zero = {
        str(v)
        for v in df_bairros.loc[df_bairros["pop_acima_800"].astype(int) <= 0, "NM_BAIRRO"]
    }
    if nomes_zero.intersection(nomes_y):
        raise ValueError("Bairro sem população acima de 800 m não pode ser desenhado.")

    n_dest = config.N_BAIRROS_DESTAQUE_RANKING
    cores_rampa = {c.upper() for c in config.RAMPA_FAIXAS_DISTANCIA}
    cor_dest = config.COR_BARRA_LIMIAR.upper()
    cor_sec = _COR_LINHA_SECUNDARIA.upper()
    for idx, b in enumerate(barras):
        cor_hex = mpl.colors.to_hex(b.get_facecolor()).upper()
        if cor_hex in cores_rampa:
            raise ValueError("Cor da barra não pode pertencer à rampa de faixas de distância.")
        if idx < n_dest and cor_hex != cor_dest:
            raise ValueError("As barras em destaque devem usar a cor do limiar.")
        if idx >= n_dest and cor_hex != cor_sec:
            raise ValueError("As demais barras devem usar cinza médio.")

    xmin, xmax = ax.get_xlim()
    ticks_esp, xmax_esp, _ = _eixo_ranking_bairros_regras(float(max(larguras)))
    ticks_x = [int(round(float(t))) for t in ax.get_xticks()]
    if abs(float(xmin)) > 1e-6 or abs(float(xmax) - xmax_esp) > 1e-6 or ticks_x != ticks_esp:
        raise ValueError("O eixo horizontal não segue os limites e ticks redondos derivados.")

    x_limite_dados_px = float(ax.transData.transform((xmax, 0.0))[0])
    for idx, row in df_pos.iterrows():
        cy = centros_y[idx]
        pop_800 = int(row["pop_acima_800"])
        pct_800 = float(row["_pct_calc_800"])
        pop_base = int(row["pop_base"])
        txts_linha = sorted(
            [t for t in ax.texts if abs(float(t.get_position()[1]) - cy) <= 1e-6],
            key=lambda t: float(t.get_position()[0]),
        )
        if len(txts_linha) != 3:
            raise ValueError("Cada linha deve ter o valor da barra e duas colunas à direita.")
        t_val, t_pct, t_pop = txts_linha
        if t_val.get_text() != proximidade.formatar_numero_br(pop_800, 0):
            raise ValueError("Texto do valor da barra incorreto.")
        if t_pct.get_text() != formatar_percentual_bairro(pct_800):
            raise ValueError("Texto do percentual do bairro incorreto.")
        if t_pop.get_text() != proximidade.formatar_numero_br(pop_base, 0):
            raise ValueError("Texto dos moradores do bairro incorreto.")

        x_val = float(t_val.get_position()[0])
        x_pct = float(t_pct.get_position()[0])
        x_pop = float(t_pop.get_position()[0])
        if not (float(pop_800) < x_val < xmax < x_pct < x_pop):
            raise ValueError("Posição horizontal dos textos da linha fora da ordem esperada.")
        if t_val.get_window_extent(renderer=renderer).x1 > x_limite_dados_px + 1e-4:
            raise ValueError("O eixo horizontal não comporta o texto da barra.")

    cabecalhos = {
        " ".join(t.get_text().splitlines())
        for t in ax.texts
        if float(t.get_position()[1]) > centros_y[0]
    }
    if cabecalhos != {"% do bairro acima de 800 m", "Moradores do bairro"}:
        raise ValueError("Cabeçalhos das colunas à direita ausentes ou incorretos.")

    if ax.get_xlabel() != "Pessoas acima de 800 m, em linha reta, de uma praça ou parque mapeado":
        raise ValueError("Rótulo do eixo horizontal incorreto.")

    pct_dest = (
        100.0 * float(df_pos["pop_acima_800"].iloc[:n_dest].sum()) / float(soma_barras)
    )
    titulo_esp = (
        f"{proximidade.formatar_numero_br(n_dest, 0)} bairros reúnem "
        f"{proximidade.formatar_numero_br(pct_dest, 1)}% das pessoas que vivem "
        "acima de 800 m de uma praça ou parque mapeado no OpenStreetMap"
    )
    nota_esp = (
        f"Os outros {proximidade.formatar_numero_br(k_sem, 0)} bairros não têm nenhuma "
        "pessoa acima de 800 m e não aparecem. As barras somam o total de pessoas "
        "acima de 800 m."
    )
    textos_fig_norm = [" ".join(t.get_text().splitlines()) for t in fig.texts]
    if titulo_esp not in textos_fig_norm:
        raise ValueError("O título da figura difere do percentual recalculado.")
    if "Base: pessoas em setores urbanos com moradores, por bairro" not in textos_fig_norm:
        raise ValueError("O subtítulo da figura está ausente ou incorreto.")
    if nota_esp not in textos_fig_norm:
        raise ValueError("A nota de leitura está ausente ou incorreta.")

    rodape_obj = min(fig.texts, key=lambda t: float(t.get_position()[1]))
    rodape_esp = (
        f"Fonte: IBGE, Censo 2022 ({config.COL_POP_MALHA}); OSM, {config.OSM_SNAPSHOT[:10]}."
    )
    if rodape_obj.get_text() != rodape_esp:
        raise ValueError("O rodapé da figura está incorreto.")

    for t in fig.findobj(mpl.text.Text):
        if t.get_visible():
            conteudo = t.get_text()
            conteudo_lower = conteudo.lower()
            for termo in _TERMOS_PROIBIDOS_FIGURA:
                if termo in conteudo_lower:
                    raise ValueError(f"Termo proibido na figura: '{termo}'.")
            if t is not rodape_obj and config.COL_POP_MALHA in conteudo:
                raise ValueError(f"Código '{config.COL_POP_MALHA}' fora do rodapé.")


def plotar_ranking_bairros_acima_800(
    df_bairros: pd.DataFrame,
    pop_acima_800_total: int | None = None,
) -> tuple[Figure, str]:
    """Desenha barras dos bairros com pessoas acima de 800 m e retorna (figura, título)."""
    aplicar_estilo_tufte()
    df_pos, k_sem = _extrair_dados_ranking_bairros(df_bairros)

    n_dest = config.N_BAIRROS_DESTAQUE_RANKING
    soma_barras = int(df_pos["pop_acima_800"].sum())
    pct_dest = 100.0 * float(df_pos["pop_acima_800"].iloc[:n_dest].sum()) / float(soma_barras)
    n_dest_str = proximidade.formatar_numero_br(n_dest, 0)
    pct_dest_str = proximidade.formatar_numero_br(pct_dest, 1)
    k_str = proximidade.formatar_numero_br(k_sem, 0)

    titulo = (
        f"{n_dest_str} bairros reúnem {pct_dest_str}% das pessoas que vivem "
        "acima de 800 m de uma praça ou parque mapeado no OpenStreetMap"
    )
    titulo_fig = (
        f"{n_dest_str} bairros reúnem {pct_dest_str}% das pessoas que vivem "
        "acima de 800 m\nde uma praça ou parque mapeado no OpenStreetMap"
    )
    subtitulo = "Base: pessoas em setores urbanos com moradores, por bairro"

    altura = 8.4
    fig, ax = plt.subplots(figsize=(config.FIG_LARGURA_COLUNA_IN, altura))
    fig.subplots_adjust(left=0.285, right=0.675, top=0.870, bottom=0.132)

    n_barras = len(df_pos)
    y_positions = [float(n_barras - 1 - i) for i in range(n_barras)]
    populacoes_800 = [int(v) for v in df_pos["pop_acima_800"]]
    percentuais_800 = [float(v) for v in df_pos["_pct_calc_800"]]
    populacoes_base = [int(v) for v in df_pos["pop_base"]]
    nomes_bairros = [str(v) for v in df_pos["NM_BAIRRO"]]
    cores = [
        config.COR_BARRA_LIMIAR if i < n_dest else _COR_LINHA_SECUNDARIA
        for i in range(n_barras)
    ]

    ticks_x, xlim_sup, offset_val = _eixo_ranking_bairros_regras(float(max(populacoes_800)))
    x_col_pct = 1.30 * xlim_sup
    x_col_pop = 1.68 * xlim_sup

    ax.barh(
        y_positions,
        populacoes_800,
        height=0.62,
        color=cores,
        edgecolor="none",
        zorder=2,
    )
    ax.plot(
        [0.0, 0.0],
        [-0.45, float(n_barras - 1) + 0.45],
        color="#666666",
        linewidth=0.6,
        zorder=3,
    )

    for idx, y_pos in enumerate(y_positions):
        pop_800 = populacoes_800[idx]
        pct_800 = percentuais_800[idx]
        pop_b = populacoes_base[idx]
        cor_txt = config.COR_BARRA_LIMIAR if idx < n_dest else "#444444"
        ax.text(
            float(pop_800) + offset_val,
            y_pos,
            proximidade.formatar_numero_br(pop_800, 0),
            ha="left",
            va="center",
            fontsize=8.0,
            color=cor_txt,
            clip_on=False,
        )
        ax.text(
            x_col_pct,
            y_pos,
            formatar_percentual_bairro(pct_800),
            ha="right",
            va="center",
            fontsize=8.0,
            color="#444444",
            clip_on=False,
        )
        ax.text(
            x_col_pop,
            y_pos,
            proximidade.formatar_numero_br(pop_b, 0),
            ha="right",
            va="center",
            fontsize=8.0,
            color="#444444",
            clip_on=False,
        )

    y_hdr = float(n_barras - 1) + 0.65
    ax.text(
        x_col_pct,
        y_hdr,
        "% do bairro\nacima de 800 m",
        ha="right",
        va="bottom",
        fontsize=8.0,
        color="#333333",
        clip_on=False,
    )
    ax.text(
        x_col_pop,
        y_hdr,
        "Moradores\ndo bairro",
        ha="right",
        va="bottom",
        fontsize=8.0,
        color="#333333",
        clip_on=False,
    )

    ax.set_xlim(0.0, xlim_sup)
    ax.set_ylim(-0.55, float(n_barras - 1) + 0.55)
    ax.set_xticks(ticks_x)
    ax.set_xticklabels(
        [proximidade.formatar_numero_br(t, 0) for t in ticks_x],
        fontsize=8.0,
        color="#444444",
    )
    ax.set_yticks(y_positions)
    ax.set_yticklabels(nomes_bairros, fontsize=8.0, color="#333333")
    ax.tick_params(axis="x", length=3, width=0.6, color="#666666", pad=3)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.set_xlabel(
        "Pessoas acima de 800 m, em linha reta, de uma praça ou parque mapeado",
        fontsize=8.0,
        color="#333333",
        labelpad=5,
    )

    aplicar_range_frame(ax, x_bounds=(0.0, xlim_sup), y_bounds=None, offset_pts=3.0)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.spines["bottom"].set_color("#666666")

    fig.text(0.026, 0.978, titulo_fig, ha="left", va="top", fontsize=9.5, color="#111111")
    fig.text(
        0.026,
        0.930,
        subtitulo,
        ha="left",
        va="top",
        fontsize=8.5,
        fontstyle="italic",
        color="#444444",
    )

    texto_nota = (
        f"Os outros {k_str} bairros não têm nenhuma pessoa acima de 800 m e não aparecem.\n"
        "As barras somam o total de pessoas acima de 800 m."
    )
    texto_rodape = (
        f"Fonte: IBGE, Censo 2022 ({config.COL_POP_MALHA}); OSM, {config.OSM_SNAPSHOT[:10]}."
    )
    _desenhar_nota_e_rodape(
        fig,
        texto_nota,
        texto_rodape,
        altura=altura,
        y_rodape_pol=0.14,
        x=0.026,
    )

    verificar_dados_ranking_bairros_acima_800(
        ax,
        df_bairros,
        pop_acima_800_total=pop_acima_800_total,
    )
    verificar_texto_figura(fig)
    return fig, titulo


def montar_titulo_halteres_quintis_renda(df_quintis: pd.DataFrame) -> str:
    """Monta o título dos halteres por quintil de renda e valida os extremos."""
    mapa_800 = {
        int(row["quintil_renda"]): float(row["pct_acima_800"])
        for _, row in df_quintis.iterrows()
    }
    for q in (1, 2, 4, 5):
        if q not in mapa_800:
            raise ValueError(f"Quintil {q} ausente na tabela de quintis.")
    q1, q2, q4, q5 = mapa_800[1], mapa_800[2], mapa_800[4], mapa_800[5]
    if min(q1, q2) <= max(q4, q5):
        raise ValueError(
            "O menor percentual entre os quintis 1 e 2 deve superar o maior entre 4 e 5."
        )
    q1_s = proximidade.formatar_numero_br(q1, 1)
    q2_s = proximidade.formatar_numero_br(q2, 1)
    q4_s = proximidade.formatar_numero_br(q4, 1)
    q5_s = proximidade.formatar_numero_br(q5, 1)
    return (
        f"Nos dois quintis de menor renda, {q1_s}% e {q2_s}% das pessoas vivem "
        "acima de 800 m de uma praça ou parque mapeado no OpenStreetMap; "
        f"nos dois de maior renda, {q4_s}% e {q5_s}%"
    )


def verificar_dados_halteres_quintis_renda_5_0(
    ax: Axes,
    df_quintis: pd.DataFrame,
) -> None:
    """Valida pontos, segmentos, ordem dos quintis, rótulos e título dos halteres."""
    titulo_ref = montar_titulo_halteres_quintis_renda(df_quintis)
    df_ord = df_quintis.sort_values("quintil_renda").reset_index(drop=True)
    if [int(v) for v in df_ord["quintil_renda"]] != [1, 2, 3, 4, 5]:
        raise ValueError("A tabela deve conter os quintis de 1 a 5.")

    fig = ax.figure
    if fig.canvas is None:
        FigureCanvasAgg(fig)
    fig.canvas.draw()

    xmin, xmax = ax.get_xlim()
    max_val = max(
        float(df_ord["pct_acima_400"].max()),
        float(df_ord["pct_acima_800"].max()),
    )
    if float(xmin) > 0.0 or float(xmax) < 60.0 or max_val > 60.0:
        raise ValueError("O eixo horizontal não comporta a faixa de 0% a 60%.")

    ticks_x = [int(round(float(t))) for t in ax.get_xticks()]
    if ticks_x != [0, 10, 20, 30, 40, 50, 60]:
        raise ValueError("Os ticks do eixo horizontal devem ir de 0 a 60 de 10 em 10.")

    if any(g.get_visible() for g in ax.xaxis.get_gridlines() + ax.yaxis.get_gridlines()):
        raise ValueError("O gráfico de halteres não deve exibir grade.")
    if ax.get_legend() is not None:
        raise ValueError("O gráfico de halteres não deve ter legenda separada.")
    if len(ax.lines) != 15:
        raise ValueError("Devem existir 5 segmentos e 10 pontos desenhados.")

    cores_proibidas = {c.upper() for c in config.RAMPA_FAIXAS_DISTANCIA} | {
        config.COR_BARRA_LIMIAR.upper(),
        config.COR_DEMAIS_SETORES_URBANOS.upper(),
    }
    cor_escura = config.COR_CINZA_ESCURO.upper()
    cor_media = config.COR_CINZA_MEDIO.upper()
    ys_linhas: list[float] = []

    for i, row in df_ord.iterrows():
        seg = ax.lines[3 * i]
        pt_800 = ax.lines[3 * i + 1]
        pt_400 = ax.lines[3 * i + 2]
        pct_800 = float(row["pct_acima_800"])
        pct_400 = float(row["pct_acima_400"])

        x_p800 = [float(v) for v in pt_800.get_xdata()]
        y_p800 = [float(v) for v in pt_800.get_ydata()]
        x_p400 = [float(v) for v in pt_400.get_xdata()]
        y_p400 = [float(v) for v in pt_400.get_ydata()]
        if len(x_p800) != 1 or len(x_p400) != 1:
            raise ValueError("Cada marcador de limiar deve conter um único ponto.")
        if abs(y_p800[0] - y_p400[0]) > 1e-6:
            raise ValueError("Os dois pontos do quintil devem estar na mesma linha.")
        y_i = y_p800[0]
        ys_linhas.append(y_i)

        if abs(x_p800[0] - pct_800) > 1e-6 or abs(x_p400[0] - pct_400) > 1e-6:
            raise ValueError("Posição horizontal de ponto diverge do valor da tabela.")

        x_seg = [float(v) for v in seg.get_xdata()]
        y_seg = [float(v) for v in seg.get_ydata()]
        if (
            len(x_seg) != 2
            or abs(x_seg[0] - pct_800) > 1e-6
            or abs(x_seg[1] - pct_400) > 1e-6
            or abs(y_seg[0] - y_i) > 1e-6
            or abs(y_seg[1] - y_i) > 1e-6
        ):
            raise ValueError("O segmento não liga exatamente os dois pontos da linha.")

        for art in (seg, pt_800, pt_400):
            if mpl.colors.to_hex(art.get_color()).upper() in cores_proibidas:
                raise ValueError("Cor proibida usada nos elementos dos halteres.")

        cor_seg = mpl.colors.to_hex(seg.get_color()).upper()
        mfc_800 = mpl.colors.to_hex(pt_800.get_markerfacecolor()).upper()
        mec_800 = mpl.colors.to_hex(pt_800.get_markeredgecolor()).upper()
        mfc_400 = mpl.colors.to_hex(pt_400.get_markerfacecolor()).upper()
        mec_400 = mpl.colors.to_hex(pt_400.get_markeredgecolor()).upper()
        if cor_seg != cor_media:
            raise ValueError("Segmento deve usar cinza médio.")
        if mfc_800 != cor_escura or mec_800 != cor_escura:
            raise ValueError("Ponto de 800 m deve ser cheio em cinza escuro.")
        if mfc_400 in (cor_escura, cor_media) or mec_400 != cor_media:
            raise ValueError("Ponto de 400 m deve ser vazado com contorno cinza médio.")
        if abs(float(pt_800.get_markersize()) - float(pt_400.get_markersize())) > 1e-6:
            raise ValueError("Os dois pontos devem ter o mesmo tamanho.")

    if not all(ys_linhas[k] > ys_linhas[k + 1] for k in range(4)):
        raise ValueError("As 5 linhas devem ordenar do 1º quintil (em cima) ao 5º (embaixo).")

    txts_esq = [t for t in ax.texts if float(t.get_position()[0]) < 0.0]
    txts_dados = [t for t in ax.texts if float(t.get_position()[0]) >= 0.0]
    if len(txts_esq) != 10 or len(txts_dados) != 12:
        raise ValueError("Quantidade incorreta de textos à esquerda ou na área de dados.")

    for i, row in df_ord.iterrows():
        q = int(row["quintil_renda"])
        y_i = ys_linhas[i]
        pct_800 = float(row["pct_acima_800"])
        pct_400 = float(row["pct_acima_400"])
        r_min = float(row["renda_min"])
        r_max = float(row["renda_max"])

        rot_q = f"{q}º quintil"
        rot_faixa = f"R$ {_fmt_int(r_min)} a {_fmt_int(r_max)}"
        achados_q = [t for t in txts_esq if t.get_text() == rot_q]
        achados_f = [t for t in txts_esq if t.get_text() == rot_faixa]
        if len(achados_q) != 1 or len(achados_f) != 1:
            raise ValueError(f"Rótulo de quintil ou faixa de renda ausente no quintil {q}.")
        if (
            achados_f[0].get_fontstyle() != "italic"
            or float(achados_f[0].get_fontsize()) >= float(achados_q[0].get_fontsize())
        ):
            raise ValueError("Faixa de renda deve estar em corpo menor e itálico.")

        s_800 = _fmt_pct(pct_800, 1)
        s_400 = _fmt_pct(pct_400, 1)
        t_800 = [
            t
            for t in txts_dados
            if t.get_text() == s_800
            and abs(float(t.get_position()[1]) - y_i) < 1e-6
            and float(t.get_position()[0]) < pct_800
        ]
        t_400 = [
            t
            for t in txts_dados
            if t.get_text() == s_400
            and abs(float(t.get_position()[1]) - y_i) < 1e-6
            and float(t.get_position()[0]) > pct_400
        ]
        if len(t_800) != 1 or len(t_400) != 1:
            raise ValueError(f"Rótulo percentual ausente ou mal posicionado no quintil {q}.")
        if mpl.colors.to_hex(t_800[0].get_color()).upper() != cor_escura:
            raise ValueError(f"Rótulo de 800 m deve usar cinza escuro no quintil {q}.")
        if mpl.colors.to_hex(t_400[0].get_color()).upper() != cor_media:
            raise ValueError(f"Rótulo de 400 m deve usar cinza médio no quintil {q}.")

        if i == 0:
            lim_800 = [
                t
                for t in txts_dados
                if t.get_text() == "acima de 800 m"
                and abs(float(t.get_position()[0]) - pct_800) < 1e-6
                and float(t.get_position()[1]) > y_i
            ]
            lim_400 = [
                t
                for t in txts_dados
                if t.get_text() == "acima de 400 m"
                and abs(float(t.get_position()[0]) - pct_400) < 1e-6
                and float(t.get_position()[1]) > y_i
            ]
            if len(lim_800) != 1 or len(lim_400) != 1:
                raise ValueError("Rótulos diretos de limiar ausentes no 1º quintil.")
            if mpl.colors.to_hex(lim_800[0].get_color()).upper() != cor_escura:
                raise ValueError("Rótulo 'acima de 800 m' deve usar cinza escuro.")
            if mpl.colors.to_hex(lim_400[0].get_color()).upper() != cor_media:
                raise ValueError("Rótulo 'acima de 400 m' deve usar cinza médio.")

    if fig.texts:
        titulo_obj = max(fig.texts, key=lambda t: float(t.get_position()[1]))
        txt_tit_norm = " ".join(titulo_obj.get_text().splitlines())
        if txt_tit_norm != titulo_ref:
            raise ValueError("O título da figura difere do enunciado calculado pelos dados.")

        rodape_obj = min(fig.texts, key=lambda t: float(t.get_position()[1]))
        cods_vars = (config.COL_POP_MALHA, config.COL_RENDA_MEDIA_RESP)
        for t in fig.findobj(mpl.text.Text):
            if t.get_visible():
                conteudo = t.get_text()
                conteudo_lower = conteudo.lower()
                for termo in _TERMOS_PROIBIDOS_FIGURA:
                    if termo in conteudo_lower:
                        raise ValueError(f"Termo proibido encontrado: '{termo}'.")
                if t is not rodape_obj:
                    for cod in cods_vars:
                        if cod in conteudo:
                            raise ValueError(f"Código de variável '{cod}' fora do rodapé.")

    verificar_texto_figura(fig)


def plotar_halteres_quintis_renda_5_0(
    df_quintis: pd.DataFrame,
    df_cobertura: pd.DataFrame,
) -> tuple[Figure, str]:
    """Desenha gráfico de halteres por quintil de renda (400 m e 800 m) e retorna (fig, título)."""
    aplicar_estilo_tufte()
    titulo = montar_titulo_halteres_quintis_renda(df_quintis)
    df_ord = df_quintis.sort_values("quintil_renda").reset_index(drop=True)

    mapa_800 = {
        int(row["quintil_renda"]): float(row["pct_acima_800"])
        for _, row in df_ord.iterrows()
    }
    q1_s = proximidade.formatar_numero_br(mapa_800[1], 1)
    q2_s = proximidade.formatar_numero_br(mapa_800[2], 1)
    q4_s = proximidade.formatar_numero_br(mapa_800[4], 1)
    q5_s = proximidade.formatar_numero_br(mapa_800[5], 1)
    titulo_fig = (
        f"Nos dois quintis de menor renda, {q1_s}% e {q2_s}% das pessoas vivem\n"
        "acima de 800 m de uma praça ou parque mapeado no OpenStreetMap;\n"
        f"nos dois de maior renda, {q4_s}% e {q5_s}%"
    )

    linha_base = df_cobertura.loc[df_cobertura["parte"] == "Base de renda"].iloc[0]
    pop_base_s = _fmt_int(int(linha_base["pop_total"]))
    set_base_s = _fmt_int(int(linha_base["n_setores"]))
    subtitulo = (
        f"Base: {pop_base_s} pessoas em {set_base_s} setores com renda do responsável divulgada"
    )

    altura = 5.2
    fig, ax = plt.subplots(figsize=(config.FIG_LARGURA_COLUNA_IN, altura))
    fig.subplots_adjust(left=0.25, right=0.92, top=0.77, bottom=0.27)

    for i, row in df_ord.iterrows():
        y_pos = float(4 - i)
        q = int(row["quintil_renda"])
        v800 = float(row["pct_acima_800"])
        v400 = float(row["pct_acima_400"])
        r_min = float(row["renda_min"])
        r_max = float(row["renda_max"])

        ax.plot(
            [v800, v400],
            [y_pos, y_pos],
            color=config.COR_CINZA_MEDIO,
            linewidth=1.2,
            zorder=2,
        )
        ax.plot(
            [v800],
            [y_pos],
            marker="o",
            markersize=6.0,
            markerfacecolor=config.COR_CINZA_ESCURO,
            markeredgecolor=config.COR_CINZA_ESCURO,
            markeredgewidth=1.2,
            linestyle="None",
            color=config.COR_CINZA_ESCURO,
            zorder=4,
        )
        ax.plot(
            [v400],
            [y_pos],
            marker="o",
            markersize=6.0,
            markerfacecolor="white",
            markeredgecolor=config.COR_CINZA_MEDIO,
            markeredgewidth=1.2,
            linestyle="None",
            color=config.COR_CINZA_MEDIO,
            zorder=4,
        )

        ax.text(
            v800 - 1.3,
            y_pos,
            _fmt_pct(v800, 1),
            ha="right",
            va="center",
            fontsize=8.0,
            color=config.COR_CINZA_ESCURO,
            zorder=5,
        )
        ax.text(
            v400 + 1.3,
            y_pos,
            _fmt_pct(v400, 1),
            ha="left",
            va="center",
            fontsize=8.0,
            color=config.COR_CINZA_MEDIO,
            zorder=5,
        )

        if i == 0:
            ax.text(
                v800,
                y_pos + 0.24,
                "acima de 800 m",
                ha="center",
                va="bottom",
                fontsize=8.0,
                color=config.COR_CINZA_ESCURO,
                clip_on=False,
            )
            ax.text(
                v400,
                y_pos + 0.24,
                "acima de 400 m",
                ha="center",
                va="bottom",
                fontsize=8.0,
                color=config.COR_CINZA_MEDIO,
                clip_on=False,
            )

        ax.text(
            -1.8,
            y_pos + 0.13,
            f"{q}º quintil",
            ha="right",
            va="center",
            fontsize=8.5,
            color=config.COR_CINZA_ESCURO,
            clip_on=False,
        )
        ax.text(
            -1.8,
            y_pos - 0.17,
            f"R$ {_fmt_int(r_min)} a {_fmt_int(r_max)}",
            ha="right",
            va="center",
            fontsize=8.0,
            fontstyle="italic",
            color=config.COR_CINZA_BASE,
            clip_on=False,
        )

    ticks_x = [0, 10, 20, 30, 40, 50, 60]
    ax.set_xlim(0.0, 66.0)
    ax.set_ylim(-0.45, 4.55)
    ax.set_yticks([])
    ax.set_xticks(ticks_x)
    ax.set_xticklabels([f"{t}%" for t in ticks_x], fontsize=8.0, color=config.COR_CINZA_ESCURO)
    ax.tick_params(axis="x", length=3, width=0.6, color=config.COR_CINZA_BASE, pad=3)
    ax.grid(False)
    ax.set_xlabel(
        "Pessoas do quintil acima de 400 m e de 800 m, em linha reta,\n"
        "de uma praça ou parque mapeado no OpenStreetMap",
        fontsize=8.0,
        color=config.COR_CINZA_ESCURO,
        labelpad=5,
    )

    aplicar_range_frame(ax, x_bounds=(0.0, 60.0), y_bounds=None, offset_pts=3.0)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.spines["bottom"].set_color(config.COR_CINZA_BASE)

    fig.text(
        0.026,
        0.968,
        titulo_fig,
        ha="left",
        va="top",
        fontsize=9.5,
        color=config.COR_CINZA_ESCURO,
    )
    fig.text(
        0.026,
        0.842,
        subtitulo,
        ha="left",
        va="top",
        fontsize=8.5,
        fontstyle="italic",
        color=config.COR_CINZA_BASE,
    )

    linha_sigilo = df_cobertura.loc[df_cobertura["parte"] == "Sigilo de renda"].iloc[0]
    set_sig_s = _fmt_int(int(linha_sigilo["n_setores"]))
    pop_sig_s = _fmt_int(int(linha_sigilo["pop_total"]))
    texto_nota = (
        "Cada percentual vale para o quintil indicado. "
        "Cada quintil reúne cerca de um quinto das pessoas.\n"
        "A ordem é pela renda média mensal do responsável no setor onde elas moram, "
        "não pela renda\n"
        f"de cada família. Ficam fora {set_sig_s} setores ({pop_sig_s} pessoas) "
        "por sigilo de renda."
    )
    texto_rodape = (
        f"Fonte: IBGE, Censo 2022 ({config.COL_POP_MALHA}, {config.COL_RENDA_MEDIA_RESP}); "
        f"OSM, {config.OSM_SNAPSHOT[:10]}."
    )
    _desenhar_nota_e_rodape(
        fig,
        texto_nota,
        texto_rodape,
        altura=altura,
        y_rodape_pol=0.12,
        x=0.026,
    )

    verificar_dados_halteres_quintis_renda_5_0(ax, df_quintis)
    verificar_texto_figura(fig)
    return fig, titulo


def montar_metadados_halteres_quintis_renda_5_0(
    df_quintis: pd.DataFrame,
    df_cobertura: pd.DataFrame,
) -> tuple[str, str]:
    """Monta legenda e texto alternativo dos halteres por quintil de renda."""
    linha_base = df_cobertura.loc[df_cobertura["parte"] == "Base de renda"].iloc[0]
    linha_sig = df_cobertura.loc[df_cobertura["parte"] == "Sigilo de renda"].iloc[0]
    linha_sem = df_cobertura.loc[df_cobertura["parte"] == "Sem moradores"].iloc[0]
    pop_base = _fmt_int(int(linha_base["pop_total"]))
    set_base = _fmt_int(int(linha_base["n_setores"]))
    set_sig = _fmt_int(int(linha_sig["n_setores"]))
    pop_sig = _fmt_int(int(linha_sig["pop_total"]))
    set_sem = _fmt_int(int(linha_sem["n_setores"]))
    limiar_400_m, limiar_800_m = config.LIMIARES_DISTANCIA_M
    l400_s = proximidade.formatar_numero_br(limiar_400_m, 0)
    l800_s = proximidade.formatar_numero_br(limiar_800_m, 0)

    legenda = (
        "Percentual das pessoas de cada quintil de renda residentes em setores "
        f"censitários urbanos acima de {l400_s} m e acima de {l800_s} m até a praça "
        "ou parque mapeado no OpenStreetMap mais próximo. "
        f"Base: {pop_base} pessoas em {set_base} setores com moradores e "
        f"renda divulgada (ficam fora {set_sig} setores com {pop_sig} pessoas "
        f"por sigilo de renda e {set_sem} setores sem moradores). "
        "Os cinco quintis reúnem cerca de um quinto das pessoas, ordenadas pela "
        "renda média mensal do responsável no setor onde moram; a renda é a do setor, "
        f"não a de cada família. Os limiares de {l400_s} m e {l800_s} m são "
        "convenções do trabalho, e a distância é medida em linha reta do ponto "
        "representativo do setor até a borda do espaço mais próximo."
    )

    pares_alt = []
    for _, row_q in df_quintis.sort_values("quintil_renda").iterrows():
        q_num = int(row_q["quintil_renda"])
        p800_s = proximidade.formatar_numero_br(float(row_q["pct_acima_800"]), 1)
        p400_s = proximidade.formatar_numero_br(float(row_q["pct_acima_400"]), 1)
        pares_alt.append(
            f"{q_num}º quintil com {p800_s}% acima de {l800_s} m e "
            f"{p400_s}% acima de {l400_s} m"
        )
    alt = (
        "Gráfico de halteres horizontais com cinco linhas ordenadas do 1º quintil "
        "(menor renda do responsável no setor, no topo) ao 5º quintil (maior renda, "
        "na base), em eixo de 0% a 60%. Em cada linha, um ponto cheio marca o "
        f"percentual acima de {l800_s} m, um ponto vazado marca o percentual acima de "
        f"{l400_s} m e um segmento fino liga os dois pontos: "
        + "; ".join(pares_alt)
        + "."
    )
    return legenda, alt


def montar_titulo_fcu_quintis_renda(df_fcu_quintis: pd.DataFrame) -> str:
    """Monta título das barras agrupadas por quintil de renda e recorte urbano."""
    if not {"quintil_renda", "recorte", "pct_acima_800"}.issubset(df_fcu_quintis.columns):
        raise ValueError("Colunas obrigatórias ausentes na tabela por quintil e recorte.")
    valores: dict[tuple[int, str], float] = {}
    for q in (1, 2):
        for rec in ("FCU", "Demais setores urbanos"):
            sub = df_fcu_quintis.loc[
                (df_fcu_quintis["quintil_renda"] == q) & (df_fcu_quintis["recorte"] == rec)
            ]
            if len(sub) != 1:
                raise ValueError(f"Linha ausente ou duplicada para quintil {q} e recorte {rec}.")
            valores[(q, rec)] = float(sub["pct_acima_800"].iloc[0])

    f1_v = valores[(1, "FCU")]
    d1_v = valores[(1, "Demais setores urbanos")]
    f2_v = valores[(2, "FCU")]
    d2_v = valores[(2, "Demais setores urbanos")]
    if not (f1_v < d1_v and f2_v < d2_v):
        raise ValueError(
            "Nos quintis 1 e 2, o percentual acima de 800 m nas FCU deve ser menor que nos demais."
        )

    f1 = proximidade.formatar_numero_br(f1_v, 1)
    f2 = proximidade.formatar_numero_br(f2_v, 1)
    d1 = proximidade.formatar_numero_br(d1_v, 1)
    d2 = proximidade.formatar_numero_br(d2_v, 1)
    return (
        "Nos dois quintis de menor renda, o percentual acima de 800 m é menor "
        f"nas Favelas e Comunidades Urbanas ({f1}% e {f2}%) do que nos demais "
        f"setores urbanos ({d1}% e {d2}%)"
    )


def listar_quintis_base_pequena_fcu(
    df_fcu_quintis: pd.DataFrame,
    df_quintis: pd.DataFrame,
    limiar_pct: float = config.LIMIAR_BASE_PEQUENA_PCT,
) -> str:
    """Lista por extenso os quintis em que a base das FCU fica abaixo do limiar percentual."""
    quintis_pequenos: list[int] = []
    for _, row_q in df_quintis.sort_values("quintil_renda").iterrows():
        q = int(row_q["quintil_renda"])
        pop_q = float(row_q["pop_base"])
        sub_fcu = df_fcu_quintis.loc[
            (df_fcu_quintis["quintil_renda"] == q) & (df_fcu_quintis["recorte"] == "FCU")
        ]
        if len(sub_fcu) != 1:
            raise ValueError(f"Linha de FCU ausente no quintil {q}.")
        pop_fcu = float(sub_fcu["pop_base"].iloc[0])
        pct_fcu = 100.0 * pop_fcu / pop_q if pop_q > 0 else 0.0
        if pct_fcu < limiar_pct:
            quintis_pequenos.append(q)

    if not quintis_pequenos:
        return ""
    itens = [f"O {quintis_pequenos[0]}º"] + [f"o {q}º" for q in quintis_pequenos[1:]]
    if len(itens) == 1:
        return f"{itens[0]} quintil"
    if len(itens) == 2:
        return f"{itens[0]} e {itens[1]} quintil"
    return f"{', '.join(itens[:-1])} e {itens[-1]} quintil"


def verificar_dados_fcu_quintis_renda_5_0(
    ax: Axes,
    df_fcu_quintis: pd.DataFrame,
    df_quintis: pd.DataFrame,
) -> None:
    """Verifica barras, somas de base, cores, textos e limites das barras por quintil e recorte."""
    titulo_ref = montar_titulo_fcu_quintis_renda(df_fcu_quintis)
    fig = ax.figure
    assert fig is not None
    if fig.canvas is None or not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    fig.canvas.draw()

    if len(df_quintis) != 5 or set(df_quintis["quintil_renda"]) != {1, 2, 3, 4, 5}:
        raise ValueError("A tabela de quintis deve conter exatamente os quintis 1 a 5.")
    if len(ax.patches) != 10:
        raise ValueError("O gráfico deve conter exatamente 10 barras horizontais.")

    xlim = ax.get_xlim()
    if abs(float(xlim[0]) - 0.0) > 1e-6 or abs(float(xlim[1]) - 40.0) > 1e-6:
        raise ValueError("O eixo horizontal deve ir de 0% a 40%.")
    if [int(round(float(t))) for t in ax.get_xticks()] != [0, 10, 20, 30, 40]:
        raise ValueError("Ticks do eixo horizontal devem ser de 10 em 10, de 0 a 40.")

    cor_fcu_ref = config.COR_BARRA_LIMIAR.upper()
    cor_dem_ref = config.COR_DEMAIS_SETORES_URBANOS.upper()
    cor_txt_dem_ref = config.COR_AMBAR_TEXTO.upper()
    cores_proibidas = {c.upper() for c in config.RAMPA_FAIXAS_DISTANCIA} | {
        config.COR_DESTAQUE.upper()
    }

    df_q_ord = df_quintis.sort_values("quintil_renda").reset_index(drop=True)
    ys_grupos: list[float] = []
    textos_validos: set[mpl.text.Text] = set()

    txts_esq = [t for t in ax.texts if float(t.get_position()[0]) < 0.0]
    txts_dir = [t for t in ax.texts if float(t.get_position()[0]) >= 0.0]

    for i, row_q in df_q_ord.iterrows():
        q = int(row_q["quintil_renda"])
        pop_q = int(row_q["pop_base"])
        r_min = float(row_q["renda_min"])
        r_max = float(row_q["renda_max"])

        sub_fcu = df_fcu_quintis.loc[
            (df_fcu_quintis["quintil_renda"] == q) & (df_fcu_quintis["recorte"] == "FCU")
        ]
        sub_dem = df_fcu_quintis.loc[
            (df_fcu_quintis["quintil_renda"] == q)
            & (df_fcu_quintis["recorte"] == "Demais setores urbanos")
        ]
        if len(sub_fcu) != 1 or len(sub_dem) != 1:
            raise ValueError(f"Recortes incompletos no quintil {q}.")
        row_fcu = sub_fcu.iloc[0]
        row_dem = sub_dem.iloc[0]

        if int(row_fcu["pop_base"]) + int(row_dem["pop_base"]) != pop_q:
            raise ValueError(f"Soma de pop_base no quintil {q} diverge da tabela de quintis.")

        p_fcu = ax.patches[2 * i]
        p_dem = ax.patches[2 * i + 1]
        if abs(float(p_fcu.get_x())) > 1e-6 or abs(float(p_dem.get_x())) > 1e-6:
            raise ValueError("As barras devem partir de zero.")

        w_fcu = float(row_fcu["pct_acima_800"])
        w_dem = float(row_dem["pct_acima_800"])
        if abs(float(p_fcu.get_width()) - w_fcu) > 1e-6:
            raise ValueError(f"Comprimento da barra FCU no quintil {q} diverge da tabela.")
        if abs(float(p_dem.get_width()) - w_dem) > 1e-6:
            raise ValueError(f"Comprimento da barra demais no quintil {q} diverge da tabela.")

        yc_fcu = float(p_fcu.get_y() + p_fcu.get_height() / 2.0)
        yc_dem = float(p_dem.get_y() + p_dem.get_height() / 2.0)
        if not (yc_fcu > yc_dem):
            raise ValueError(f"Barra FCU deve ficar acima da barra demais no quintil {q}.")
        ys_grupos.append(0.5 * (yc_fcu + yc_dem))

        for patch_b, cor_ref_b, nome_b in (
            (p_fcu, cor_fcu_ref, "FCU"),
            (p_dem, cor_dem_ref, "demais setores urbanos"),
        ):
            rgba_b = patch_b.get_facecolor()
            hex_b = mpl.colors.to_hex(rgba_b).upper()
            if float(rgba_b[3]) < 0.99:
                raise ValueError(
                    f"Barra de {nome_b} no quintil {q} deve ser preenchida."
                )
            if hex_b in cores_proibidas or hex_b != cor_ref_b:
                raise ValueError(f"Cor da barra de {nome_b} diverge do padrão.")

        rot_q = f"{q}º quintil"
        rot_faixa = f"R$ {_fmt_int(r_min)} a {_fmt_int(r_max)}"
        achados_q = [t for t in txts_esq if t.get_text() == rot_q]
        achados_f = [t for t in txts_esq if t.get_text() == rot_faixa]
        if len(achados_q) != 1 or len(achados_f) != 1:
            raise ValueError(f"Rótulo de quintil ou faixa de renda ausente no quintil {q}.")
        if (
            achados_f[0].get_fontstyle() != "italic"
            or float(achados_f[0].get_fontsize()) >= float(achados_q[0].get_fontsize())
        ):
            raise ValueError("Faixa de renda deve estar em corpo menor e itálico.")
        textos_validos.update([achados_q[0], achados_f[0]])

        for yc_b, w_b, pop_b, rec_b, cor_txt_b in (
            (yc_fcu, w_fcu, int(row_fcu["pop_base"]), "FCU", cor_fcu_ref),
            (
                yc_dem,
                w_dem,
                int(row_dem["pop_base"]),
                "Demais setores urbanos",
                cor_txt_dem_ref,
            ),
        ):
            s_pct = _fmt_pct(w_b, 1)
            s_pop = _fmt_int(pop_b)
            txts_linha = [
                t for t in txts_dir if abs(float(t.get_position()[1]) - yc_b) <= 1e-6
            ]
            t_pct = [
                t
                for t in txts_linha
                if t.get_text() == s_pct and 0.0 <= float(t.get_position()[0]) <= 40.0
            ]
            t_pop = [
                t
                for t in txts_linha
                if t.get_text() == s_pop and float(t.get_position()[0]) > 40.0
            ]
            if len(t_pct) != 1 or len(t_pop) != 1:
                raise ValueError(f"Texto de percentual ou de base inválido no quintil {q}.")
            if mpl.colors.to_hex(t_pct[0].get_color()).upper() != cor_txt_b:
                raise ValueError(f"Cor incorreta no percentual de {rec_b} no quintil {q}.")
            if mpl.colors.to_hex(t_pop[0].get_color()).upper() != cor_txt_b:
                raise ValueError(f"Cor incorreta na base de {rec_b} no quintil {q}.")
            textos_validos.update([t_pct[0], t_pop[0]])

            if i == 0:
                nome_exib = _nome_grupo_exibicao(rec_b)
                t_nome = [t for t in txts_linha if t.get_text() == nome_exib]
                if len(t_nome) != 1:
                    raise ValueError(f"Rótulo direto do grupo {nome_exib} ausente no 1º quintil.")
                if mpl.colors.to_hex(t_nome[0].get_color()).upper() != cor_txt_b:
                    raise ValueError(f"Cor incorreta no rótulo direto de {nome_exib}.")
                textos_validos.add(t_nome[0])

    if any(ys_grupos[k] <= ys_grupos[k + 1] for k in range(len(ys_grupos) - 1)):
        raise ValueError("Os quintis devem estar ordenados do 1º (no topo) ao 5º (na base).")

    t_hdr = [
        t
        for t in txts_dir
        if t.get_text() == "Pessoas na base" and float(t.get_position()[0]) > 40.0
    ]
    if len(t_hdr) != 1:
        raise ValueError("Cabeçalho 'Pessoas na base' ausente ou dentro da área de dados.")
    textos_validos.add(t_hdr[0])

    if len(textos_validos) != len(ax.texts):
        raise ValueError("Há texto solto ou não verificado nos eixos.")

    if fig.texts:
        titulo_obj = max(fig.texts, key=lambda t: float(t.get_position()[1]))
        txt_tit_norm = " ".join(titulo_obj.get_text().splitlines())
        if txt_tit_norm != titulo_ref:
            raise ValueError("O título desenhado na figura diverge do título calculado.")
        xs_fig = {round(float(t.get_position()[0]), 6) for t in fig.texts}
        if len(xs_fig) != 1:
            raise ValueError(
                "Título, subtítulo, nota e rodapé devem alinhar na mesma margem esquerda."
            )

    verificar_texto_figura(fig)


def plotar_barras_fcu_quintis_renda_5_0(
    df_fcu_quintis: pd.DataFrame,
    df_quintis: pd.DataFrame,
    df_cobertura: pd.DataFrame,
) -> tuple[Figure, str]:
    """Desenha barras agrupadas por quintil de renda (FCU e demais) acima de 800 m."""
    aplicar_estilo_tufte()
    titulo = montar_titulo_fcu_quintis_renda(df_fcu_quintis)
    df_q_ord = df_quintis.sort_values("quintil_renda").reset_index(drop=True)

    f1 = proximidade.formatar_numero_br(
        float(
            df_fcu_quintis.loc[
                (df_fcu_quintis["quintil_renda"] == 1) & (df_fcu_quintis["recorte"] == "FCU"),
                "pct_acima_800",
            ].iloc[0]
        ),
        1,
    )
    f2 = proximidade.formatar_numero_br(
        float(
            df_fcu_quintis.loc[
                (df_fcu_quintis["quintil_renda"] == 2) & (df_fcu_quintis["recorte"] == "FCU"),
                "pct_acima_800",
            ].iloc[0]
        ),
        1,
    )
    d1 = proximidade.formatar_numero_br(
        float(
            df_fcu_quintis.loc[
                (df_fcu_quintis["quintil_renda"] == 1)
                & (df_fcu_quintis["recorte"] == "Demais setores urbanos"),
                "pct_acima_800",
            ].iloc[0]
        ),
        1,
    )
    d2 = proximidade.formatar_numero_br(
        float(
            df_fcu_quintis.loc[
                (df_fcu_quintis["quintil_renda"] == 2)
                & (df_fcu_quintis["recorte"] == "Demais setores urbanos"),
                "pct_acima_800",
            ].iloc[0]
        ),
        1,
    )
    titulo_fig = (
        "Nos dois quintis de menor renda, o percentual acima de 800 m é menor\n"
        f"nas Favelas e Comunidades Urbanas ({f1}% e {f2}%) do que nos demais\n"
        f"setores urbanos ({d1}% e {d2}%)"
    )

    linha_base = df_cobertura.loc[df_cobertura["parte"] == "Base de renda"].iloc[0]
    pop_base_s = _fmt_int(int(linha_base["pop_total"]))
    set_base_s = _fmt_int(int(linha_base["n_setores"]))
    subtitulo = (
        f"Base: {pop_base_s} pessoas em {set_base_s} setores com renda do responsável divulgada"
    )

    altura = 5.8
    fig, ax = plt.subplots(figsize=(config.FIG_LARGURA_COLUNA_IN, altura))
    fig.subplots_adjust(left=0.22, right=0.60, top=0.77, bottom=0.26)

    dy = 0.17
    bar_h = 0.26
    x_col_pop = 74.0
    lista_peq = listar_quintis_base_pequena_fcu(df_fcu_quintis, df_quintis)

    ax.plot(
        [0.0, 0.0],
        [-0.36, 4.36],
        color=config.COR_CINZA_BASE,
        linewidth=0.6,
        zorder=3,
    )

    for i, row_q in df_q_ord.iterrows():
        y_grupo = float(4 - i)
        q = int(row_q["quintil_renda"])
        r_min = float(row_q["renda_min"])
        r_max = float(row_q["renda_max"])

        row_fcu = df_fcu_quintis.loc[
            (df_fcu_quintis["quintil_renda"] == q) & (df_fcu_quintis["recorte"] == "FCU")
        ].iloc[0]
        row_dem = df_fcu_quintis.loc[
            (df_fcu_quintis["quintil_renda"] == q)
            & (df_fcu_quintis["recorte"] == "Demais setores urbanos")
        ].iloc[0]

        y_fcu = y_grupo + dy
        y_dem = y_grupo - dy
        w_fcu = float(row_fcu["pct_acima_800"])
        w_dem = float(row_dem["pct_acima_800"])
        pop_fcu = int(row_fcu["pop_base"])
        pop_dem = int(row_dem["pop_base"])

        ax.barh(
            y_fcu,
            w_fcu,
            height=bar_h,
            left=0.0,
            color=config.COR_BARRA_LIMIAR,
            edgecolor="none",
            zorder=2,
        )
        ax.barh(
            y_dem,
            w_dem,
            height=bar_h,
            left=0.0,
            color=config.COR_DEMAIS_SETORES_URBANOS,
            edgecolor="none",
            zorder=2,
        )

        ax.text(
            -1.5,
            y_grupo + 0.15,
            f"{q}º quintil",
            ha="right",
            va="center",
            fontsize=8.5,
            color=config.COR_CINZA_ESCURO,
            clip_on=False,
        )
        ax.text(
            -1.5,
            y_grupo - 0.17,
            f"R$ {_fmt_int(r_min)} a {_fmt_int(r_max)}",
            ha="right",
            va="center",
            fontsize=8.0,
            fontstyle="italic",
            color=config.COR_CINZA_BASE,
            clip_on=False,
        )

        for y_b, w_b, pop_b, rec_b, cor_txt_b in (
            (y_fcu, w_fcu, pop_fcu, "FCU", config.COR_BARRA_LIMIAR),
            (y_dem, w_dem, pop_dem, "Demais setores urbanos", config.COR_AMBAR_TEXTO),
        ):
            ax.text(
                w_b + 0.6,
                y_b,
                _fmt_pct(w_b, 1),
                ha="left",
                va="center",
                fontsize=8.0,
                color=cor_txt_b,
                clip_on=False,
            )
            ax.text(
                x_col_pop,
                y_b,
                _fmt_int(pop_b),
                ha="right",
                va="center",
                fontsize=8.0,
                color=cor_txt_b,
                clip_on=False,
            )
            if i == 0:
                ax.text(
                    w_b + 6.2,
                    y_b,
                    _nome_grupo_exibicao(rec_b),
                    ha="left",
                    va="center",
                    fontsize=8.0,
                    color=cor_txt_b,
                    clip_on=False,
                )

    ax.text(
        x_col_pop,
        4.48,
        "Pessoas na base",
        ha="right",
        va="bottom",
        fontsize=8.0,
        color=config.COR_CINZA_ESCURO,
        clip_on=False,
    )

    ticks_x = [0, 10, 20, 30, 40]
    ax.set_xlim(0.0, 40.0)
    ax.set_ylim(-0.50, 4.55)
    ax.set_yticks([])
    ax.set_xticks(ticks_x)
    ax.set_xticklabels([f"{t}%" for t in ticks_x], fontsize=8.0, color=config.COR_CINZA_ESCURO)
    ax.tick_params(axis="x", length=3, width=0.6, color=config.COR_CINZA_BASE, pad=3)
    ax.grid(False)
    ax.set_xlabel(
        "Pessoas do grupo acima de 800 m, em linha reta,\n"
        "de uma praça ou parque mapeado no OpenStreetMap",
        fontsize=8.0,
        color=config.COR_CINZA_ESCURO,
        labelpad=5,
    )

    aplicar_range_frame(ax, x_bounds=(0.0, 40.0), y_bounds=None, offset_pts=3.0)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.spines["bottom"].set_color(config.COR_CINZA_BASE)

    fig.text(
        0.026,
        0.968,
        titulo_fig,
        ha="left",
        va="top",
        fontsize=9.5,
        color=config.COR_CINZA_ESCURO,
    )
    fig.text(
        0.026,
        0.848,
        subtitulo,
        ha="left",
        va="top",
        fontsize=8.5,
        fontstyle="italic",
        color=config.COR_CINZA_BASE,
    )

    linha_sigilo = df_cobertura.loc[df_cobertura["parte"] == "Sigilo de renda"].iloc[0]
    set_sig_s = _fmt_int(int(linha_sigilo["n_setores"]))
    pop_sig_s = _fmt_int(int(linha_sigilo["pop_total"]))
    if lista_peq:
        texto_nota = (
            "Cada percentual vale para o grupo e o quintil indicados. "
            "Os quintis são ordenados pela renda média\n"
            f"mensal do responsável no setor. {lista_peq} têm poucas pessoas "
            "nas Favelas e\n"
            "Comunidades Urbanas (veja a coluna Pessoas na base), e com poucas "
            "pessoas o percentual varia muito.\n"
            f"Ficam fora {set_sig_s} setores "
            f"({pop_sig_s} pessoas) por sigilo de renda."
        )
    else:
        texto_nota = (
            "Cada percentual vale para o grupo e o quintil indicados. "
            "Os quintis são ordenados pela renda\n"
            f"média mensal do responsável no setor. Ficam fora {set_sig_s} setores "
            f"({pop_sig_s} pessoas) por sigilo de renda."
        )

    texto_rodape = (
        f"Fonte: IBGE, Censo 2022 ({config.COL_POP_MALHA}, {config.COL_RENDA_MEDIA_RESP}); "
        f"OSM, {config.OSM_SNAPSHOT[:10]}."
    )
    _desenhar_nota_e_rodape(
        fig,
        texto_nota,
        texto_rodape,
        altura=altura,
        y_rodape_pol=0.11,
        x=0.026,
    )

    verificar_dados_fcu_quintis_renda_5_0(ax, df_fcu_quintis, df_quintis)
    verificar_texto_figura(fig)
    return fig, titulo


def montar_metadados_barras_fcu_quintis_renda_5_0(
    df_fcu_quintis: pd.DataFrame,
    df_quintis: pd.DataFrame,
    df_cobertura: pd.DataFrame,
) -> tuple[str, str]:
    """Monta legenda e texto alternativo das barras por quintil de renda e recorte urbano."""
    linha_base = df_cobertura.loc[df_cobertura["parte"] == "Base de renda"].iloc[0]
    linha_sig = df_cobertura.loc[df_cobertura["parte"] == "Sigilo de renda"].iloc[0]
    linha_sem = df_cobertura.loc[df_cobertura["parte"] == "Sem moradores"].iloc[0]
    pop_base = _fmt_int(int(linha_base["pop_total"]))
    set_base = _fmt_int(int(linha_base["n_setores"]))
    set_sig = _fmt_int(int(linha_sig["n_setores"]))
    pop_sig = _fmt_int(int(linha_sig["pop_total"]))
    set_sem = _fmt_int(int(linha_sem["n_setores"]))
    _, limiar_800_m = config.LIMIARES_DISTANCIA_M
    l800_s = proximidade.formatar_numero_br(limiar_800_m, 0)
    lim_peq_s = proximidade.formatar_numero_br(config.LIMIAR_BASE_PEQUENA_PCT, 0)

    legenda = (
        "Percentual das pessoas de cada grupo (Favelas e Comunidades Urbanas e "
        f"demais setores urbanos), dentro de cada quintil de renda, acima de {l800_s} m "
        "até a praça ou parque mapeado no OpenStreetMap mais próximo, acompanhado "
        "da população na base de cada barra. "
        f"Base: {pop_base} pessoas em {set_base} setores com moradores e "
        f"renda divulgada (ficam fora {set_sig} setores com {pop_sig} pessoas "
        f"por sigilo de renda e {set_sem} setores sem moradores). "
        "Os cinco quintis reúnem cerca de um quinto das pessoas da base de renda, "
        "ordenadas pela renda média mensal do responsável no setor onde moram; "
        f"o limiar de {l800_s} m e a marcação de base pequena abaixo de {lim_peq_s}% "
        "das pessoas do quintil são convenções do trabalho."
    )

    partes_alt = []
    for _, row_q in df_quintis.sort_values("quintil_renda").iterrows():
        q_num = int(row_q["quintil_renda"])
        sub_q = df_fcu_quintis.loc[df_fcu_quintis["quintil_renda"] == q_num]
        row_fcu = sub_q.loc[sub_q["recorte"] == "FCU"].iloc[0]
        row_dem = sub_q.loc[sub_q["recorte"] == "Demais setores urbanos"].iloc[0]
        pf_s = proximidade.formatar_numero_br(float(row_fcu["pct_acima_800"]), 1)
        pd_s = proximidade.formatar_numero_br(float(row_dem["pct_acima_800"]), 1)
        bf_s = _fmt_int(int(row_fcu["pop_base"]))
        bd_s = _fmt_int(int(row_dem["pop_base"]))
        partes_alt.append(
            f"{q_num}º quintil: Favelas e Comunidades Urbanas com {pf_s}% "
            f"({bf_s} pessoas na base) e demais setores urbanos com {pd_s}% "
            f"({bd_s} pessoas na base)"
        )
    alt = (
        "Gráfico de barras horizontais agrupadas em cinco quintis de renda do "
        "responsável no setor (do 1º no topo ao 5º na base), em eixo de 0% a 40% "
        f"para o percentual acima de {l800_s} m, com coluna à direita informando "
        "as pessoas na base de cada barra: "
        + "; ".join(partes_alt)
        + "."
    )
    return legenda, alt


ROTULOS_CRITERIOS_EQUIPAMENTO_6_0: tuple[str, str, str] = (
    "Todas as praças e parques mapeados",
    "Com ao menos um tipo de equipamento mapeado",
    "Com dois ou mais tipos de equipamento mapeado",
)
_COLUNAS_CRITERIOS_6_0: tuple[str, ...] = ("n_espacos", "pop_acima_800", "pop_base", "n_setores")
_PALAVRAS_PROIBIDAS_6_0: tuple[str, ...] = (
    "cenário",
    "cenario",
    "score",
    "categoria",
    "déficit",
    "deficit",
    "qualidade",
    "acesso",
    "lacuna",
    "crítico",
    "área verde",
    "porte",
    *_TERMOS_PROIBIDOS_FIGURA,
)
_CORES_TEXTO_6_0: tuple[str, ...] = ("#000000", config.COR_CINZA_ESCURO.lower())
_MARGEM_X_6_0 = 0.026
_X_COL_PESSOAS_6_0 = 0.975
_TICKS_X_6_0: tuple[int, ...] = (0, 20, 40, 60, 80, 100)
_Y_LINHAS_6_0: tuple[float, float, float] = (2.0, 1.0, 0.0)
_ALTURA_BARRA_6_0 = 0.5


def _conferir_tabela_criterios_6_0(df_linhas: pd.DataFrame) -> None:
    faltam = [c for c in _COLUNAS_CRITERIOS_6_0 if c not in df_linhas.columns]
    if faltam:
        raise KeyError(f"Colunas ausentes na tabela da figura: {faltam}")
    if len(df_linhas) != len(ROTULOS_CRITERIOS_EQUIPAMENTO_6_0):
        raise ValueError(f"A tabela da figura precisa de 3 linhas; recebeu {len(df_linhas)}.")
    if (df_linhas["pop_base"] <= 0).any():
        raise ValueError("População da base precisa ser positiva.")
    if df_linhas["pop_base"].nunique() != 1 or df_linhas["n_setores"].nunique() != 1:
        raise ValueError("As três linhas precisam ter a mesma base (pessoas e setores).")
    fora = (df_linhas["pop_acima_800"] < 0) | (df_linhas["pop_acima_800"] > df_linhas["pop_base"])
    if fora.any():
        raise ValueError("Pessoas acima de 800 m fora do intervalo [0, pop_base].")


def _checar_palavras_proibidas_6_0(texto: str) -> None:
    texto_lower = texto.lower()
    for termo in _PALAVRAS_PROIBIDAS_6_0:
        if termo in texto_lower:
            raise AssertionError(f"Palavra proibida '{termo}' no texto: '{texto}'")
    padrao_regra = r"\b[BC]\b|(?<![.!?]\s)(?<!^)\bA\b|\bA(?=\s*[:)\-–—/,]|$)"
    if re.search(padrao_regra, texto):
        raise AssertionError(f"Letra de regra interna (A/B/C) no texto: '{texto}'")


def _quebrar_linhas_6_0(texto: str, largura: int) -> str:
    protegido = re.sub(r"(\d) m\b", "\\1\u00a0m", texto)
    linhas = textwrap.wrap(protegido, width=largura, break_on_hyphens=False)
    return "\n".join(linhas).replace("\u00a0", " ")


def calcular_pct_criterios_equipamento_6_0(df_linhas: pd.DataFrame) -> list[float]:
    """Parcela exata (em %) da população da base a mais de 800 m em cada linha, na ordem dada."""
    _conferir_tabela_criterios_6_0(df_linhas)
    return [
        100.0 * float(p) / float(b)
        for p, b in zip(df_linhas["pop_acima_800"], df_linhas["pop_base"], strict=True)
    ]


def _textos_criterios_equipamento_6_0(df_linhas: pd.DataFrame) -> dict[str, Any]:
    pcts = calcular_pct_criterios_equipamento_6_0(df_linhas)
    lim_800 = proximidade.formatar_numero_br(config.LIMIARES_DISTANCIA_M[1])
    rotulos = []
    for rotulo, n_esp in zip(
        ROTULOS_CRITERIOS_EQUIPAMENTO_6_0, df_linhas["n_espacos"], strict=True
    ):
        n_int = int(n_esp)
        palavra = "espaço" if n_int == 1 else "espaços"
        rotulos.append(f"{rotulo}\n({_fmt_int(n_int)} {palavra})")
    valores = [_fmt_pct(p, 1) for p in pcts]
    pessoas = [_fmt_int(int(p)) for p in df_linhas["pop_acima_800"]]
    titulo_corrido = (
        "Contando apenas os espaços com ao menos um tipo de equipamento mapeado, "
        f"a parcela da população a mais de {lim_800} m de uma praça ou parque "
        f"passa de {valores[0]} para {valores[1]}; com dois ou mais tipos, "
        f"para {valores[2]}"
    )
    pop_base = _fmt_int(int(df_linhas["pop_base"].iloc[0]))
    n_setores = _fmt_int(int(df_linhas["n_setores"].iloc[0]))
    buffer_s = proximidade.formatar_numero_br(config.BUFFER_EQUIPAMENTOS_M)
    nota_corrida = (
        "Equipamento mapeado: parque infantil, quadra ou campo esportivo, equipamento de "
        "ginástica, banco ou iluminação, registrados no OpenStreetMap no interior da praça "
        f"ou parque ou a até {buffer_s} m de sua borda (iluminação: apenas no interior). "
        "Quadra com iluminação mapeada contabiliza dois tipos. A ausência de registro no "
        "OpenStreetMap não implica ausência de equipamento."
    )
    return {
        "pcts": pcts,
        "valores": valores,
        "pessoas": pessoas,
        "rotulos": rotulos,
        "titulo_corrido": titulo_corrido,
        "titulo": _quebrar_linhas_6_0(titulo_corrido, 80),
        "subtitulo": f"Base: {pop_base} pessoas em {n_setores} setores urbanos com moradores",
        "cabecalho": (
            f"Parcela da população a mais de {lim_800} m, em linha reta, "
            "do espaço mais próximo que atende ao critério"
        ),
        "nota": _quebrar_linhas_6_0(nota_corrida, 105),
        "rodape": (
            f"Fonte: IBGE, Censo Demográfico 2022; OpenStreetMap, {config.OSM_SNAPSHOT[:10]}. "
            f"Variável: população total do setor ({config.COL_POP_MALHA})."
        ),
        "pessoas_cab": f"Pessoas\na mais de {lim_800} m",
        "lim_800": lim_800,
        "pop_base": pop_base,
        "n_setores": n_setores,
    }


def verificar_dados_criterios_equipamento_6_0(
    fig: Figure, ax: Axes, df_linhas: pd.DataFrame
) -> None:
    """Confere barras, eixo, textos, cores, margens e palavras; silenciosa se tudo bate."""
    pcts = calcular_pct_criterios_equipamento_6_0(df_linhas)
    for i in range(1, len(pcts)):
        if pcts[i] < pcts[i - 1]:
            raise AssertionError(
                f"Ordem quebrada: a linha {i + 1} ({pcts[i]:.4f}%) é menor que a "
                f"linha {i} ({pcts[i - 1]:.4f}%)."
            )
    textos = _textos_criterios_equipamento_6_0(df_linhas)

    x_min, x_max = ax.get_xlim()
    if abs(x_min) > 1e-9 or abs(x_max - 100.0) > 1e-9:
        raise AssertionError(f"Eixo horizontal deveria ir de 0 a 100: ({x_min}, {x_max}).")
    ticks = [float(t) for t in ax.get_xticks()]
    if ticks != [float(t) for t in _TICKS_X_6_0]:
        raise AssertionError(f"Ticks inesperados: {ticks}")
    rot_ticks = [t.get_text() for t in ax.get_xticklabels()]
    if rot_ticks != [f"{t}%" for t in _TICKS_X_6_0]:
        raise AssertionError(f"Rótulos de tick inesperados: {rot_ticks}")

    barras = [p for p in ax.patches if isinstance(p, mpl.patches.Rectangle)]
    if len(barras) != len(pcts):
        raise AssertionError(f"Esperadas {len(pcts)} barras; há {len(barras)}.")
    barras = sorted(barras, key=lambda p: -(p.get_y() + p.get_height() / 2.0))
    if len({round(p.get_height(), 9) for p in barras}) != 1:
        raise AssertionError("Barras com espessuras diferentes.")
    cor_barra = mcolors.to_hex(config.RAMPA_FAIXAS_DISTANCIA[2])
    for i, (barra, pct) in enumerate(zip(barras, pcts, strict=True)):
        if abs(barra.get_x()) > 1e-9:
            raise AssertionError(f"Barra {i + 1} não parte de zero.")
        if abs(barra.get_width() - pct) > 1e-9:
            raise AssertionError(f"Barra {i + 1}: {barra.get_width()} != {pct}.")
        if abs(barra.get_y() + barra.get_height() / 2.0 - _Y_LINHAS_6_0[i]) > 1e-9:
            raise AssertionError(f"Barra {i + 1} fora da posição da linha.")
        if mcolors.to_hex(barra.get_facecolor()) != cor_barra:
            raise AssertionError(f"Barra {i + 1} com cor diferente de {cor_barra}.")
    larguras = [b.get_width() for b in barras]
    for i in range(1, len(larguras)):
        if larguras[i] < larguras[i - 1]:
            raise AssertionError("Barras desenhadas fora da ordem crescente.")

    por_gid = {
        t.get_gid(): t for t in fig.findobj(mpl.text.Text) if t.get_gid() and t.get_visible()
    }
    esperado: dict[str, str] = {
        "titulo": textos["titulo"],
        "subtitulo": textos["subtitulo"],
        "cabecalho": textos["cabecalho"],
        "nota": textos["nota"],
        "rodape": textos["rodape"],
        "pessoas_cab": textos["pessoas_cab"],
    }
    for i in range(len(pcts)):
        n_esp = int(df_linhas["n_espacos"].iloc[i])
        pop_800 = int(df_linhas["pop_acima_800"].iloc[i])
        valor_direto = f"{pcts[i]:.1f}".replace(".", ",") + "%"
        pessoas_direto = f"{pop_800:,}".replace(",", ".")
        n_direto = f"{n_esp:,}".replace(",", ".")
        if textos["valores"][i] != valor_direto or textos["pessoas"][i] != pessoas_direto:
            raise AssertionError(f"Formatação da linha {i + 1} diverge da tabela.")
        if f"({n_direto} espaço" not in textos["rotulos"][i]:
            raise AssertionError(f"Contagem de espaços da linha {i + 1} diverge da tabela.")
        esperado[f"rotulo_{i}"] = textos["rotulos"][i]
        esperado[f"valor_{i}"] = textos["valores"][i]
        esperado[f"pessoas_{i}"] = textos["pessoas"][i]
    for gid, txt in esperado.items():
        if gid not in por_gid:
            raise AssertionError(f"Texto '{gid}' ausente da figura.")
        if por_gid[gid].get_text() != txt:
            raise AssertionError(f"Texto '{gid}' diverge: '{por_gid[gid].get_text()}' != '{txt}'")

    titulo = por_gid["titulo"].get_text()
    titulo_norm = titulo.replace("\n", " ")
    if titulo_norm != textos["titulo_corrido"]:
        raise AssertionError("Título quebrado em linhas não reproduz o título corrido.")
    trecho_numeros = (
        f"passa de {textos['valores'][0]} para {textos['valores'][1]}; "
        f"com dois ou mais tipos, para {textos['valores'][2]}"
    )
    if not titulo_norm.rstrip().endswith(trecho_numeros):
        raise AssertionError("Números do título não batem com as três linhas.")
    if len(titulo.split("\n")) > 3:
        raise AssertionError("Título com mais de 3 linhas.")
    for gid in ("subtitulo", "cabecalho", "rodape"):
        if "\n" in por_gid[gid].get_text():
            raise AssertionError(f"'{gid}' deveria ter uma linha só.")
    for i in range(len(pcts)):
        if len(textos["rotulos"][i].split("\n")) > 2:
            raise AssertionError(f"Rótulo da linha {i + 1} com mais de 2 linhas.")
        for prefixo in ("rotulo", "valor", "pessoas"):
            y_txt = float(por_gid[f"{prefixo}_{i}"].get_position()[1])
            if abs(y_txt - _Y_LINHAS_6_0[i]) > 1e-9:
                raise AssertionError(f"'{prefixo}_{i}' desalinhado da barra.")
        if abs(float(por_gid[f"valor_{i}"].get_position()[0]) - pcts[i]) > 1e-9:
            raise AssertionError(f"Rótulo de valor da linha {i + 1} fora do fim da barra.")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bb_ax = ax.get_window_extent(renderer=renderer)
    x0_margens = [
        por_gid[g].get_window_extent(renderer=renderer).x0
        for g in ("titulo", "subtitulo", "cabecalho", "nota", "rodape")
    ]
    if max(x0_margens) - min(x0_margens) > 0.5:
        raise AssertionError(f"Margens esquerdas desalinhadas: {x0_margens}")
    for i in range(len(pcts)):
        bb_pes = por_gid[f"pessoas_{i}"].get_window_extent(renderer=renderer)
        bb_val = por_gid[f"valor_{i}"].get_window_extent(renderer=renderer)
        bb_rot = por_gid[f"rotulo_{i}"].get_window_extent(renderer=renderer)
        if bb_pes.x0 <= bb_ax.x1 or bb_pes.x0 <= bb_val.x1:
            raise AssertionError(f"Coluna Pessoas invade a área de dados na linha {i + 1}.")
        if bb_rot.x1 >= bb_ax.x0:
            raise AssertionError(f"Rótulo da linha {i + 1} não fica à esquerda do eixo.")

    for t in fig.findobj(mpl.text.Text):
        if not t.get_visible() or t.get_text().strip() == "":
            continue
        if mcolors.to_hex(t.get_color()).lower() not in _CORES_TEXTO_6_0:
            raise AssertionError(f"Texto com cor não permitida: '{t.get_text()}'")
        _checar_palavras_proibidas_6_0(t.get_text())


def plotar_barras_criterios_equipamento_6_0(df_linhas: pd.DataFrame) -> tuple[Figure, str]:
    """Desenha três barras horizontais: parcela da população a mais de 800 m por regra de contagem.

    ``df_linhas`` tem 3 linhas, do critério mais amplo ao mais exigente, com as colunas
    ``n_espacos``, ``pop_acima_800``, ``pop_base`` e ``n_setores``. Retorna a figura e o título.
    """
    aplicar_estilo_tufte()
    textos = _textos_criterios_equipamento_6_0(df_linhas)
    pcts = textos["pcts"]
    cor_txt = config.COR_CINZA_ESCURO
    largura = config.FIG_LARGURA_COLUNA_IN
    altura = 4.0

    def fy(pol: float) -> float:
        return pol / altura

    def fx(pol: float) -> float:
        return pol / largura

    fig = plt.figure(figsize=(largura, altura))
    ax = fig.add_axes((0.45, 0.30, 0.35, 0.40))
    renderer = fig.canvas.get_renderer()
    inv_fig = fig.transFigure.inverted()

    def caixa(t: mpl.text.Text) -> Any:
        return t.get_window_extent(renderer=renderer).transformed(inv_fig)

    t_tit = fig.text(
        _MARGEM_X_6_0, 1.0 - fy(0.10), textos["titulo"], ha="left", va="top",
        fontsize=9.5, color=cor_txt, gid="titulo",
    )
    t_sub = fig.text(
        _MARGEM_X_6_0, caixa(t_tit).y0 - fy(0.08), textos["subtitulo"], ha="left", va="top",
        fontsize=8.5, fontstyle="italic", color=cor_txt, gid="subtitulo",
    )
    y_cab = caixa(t_sub).y0 - fy(0.20)
    t_cab = fig.text(
        _MARGEM_X_6_0, y_cab, textos["cabecalho"], ha="left", va="top",
        fontsize=8.0, color=cor_txt, gid="cabecalho",
    )
    t_pes_cab = fig.text(
        _X_COL_PESSOAS_6_0, y_cab, textos["pessoas_cab"], ha="right", va="top",
        fontsize=8.0, color=cor_txt, multialignment="right", gid="pessoas_cab",
    )
    t_rod = fig.text(
        _MARGEM_X_6_0, fy(0.10), textos["rodape"], ha="left", va="bottom",
        fontsize=8.0, fontstyle="italic", color=cor_txt, gid="rodape",
    )
    t_nota = fig.text(
        _MARGEM_X_6_0, caixa(t_rod).y1 + fy(0.08), textos["nota"], ha="left", va="bottom",
        fontsize=8.0, fontstyle="italic", color=cor_txt, gid="nota",
    )

    trans_rotulo = offset_copy(ax.get_yaxis_transform(), fig=fig, x=-5.0, units="points")
    trans_valor = offset_copy(ax.transData, fig=fig, x=3.0, units="points")
    trans_pessoas = blended_transform_factory(fig.transFigure, ax.transData)
    ax.barh(
        list(_Y_LINHAS_6_0), pcts, height=_ALTURA_BARRA_6_0, left=0.0,
        color=config.RAMPA_FAIXAS_DISTANCIA[2], edgecolor="none", zorder=2,
    )
    t_rotulos, t_valores, t_pessoas = [], [], []
    for i, y_linha in enumerate(_Y_LINHAS_6_0):
        t_rotulos.append(ax.text(
            0.0, y_linha, textos["rotulos"][i], transform=trans_rotulo, ha="right",
            va="center", multialignment="right", fontsize=8.5, color=cor_txt,
            clip_on=False, gid=f"rotulo_{i}",
        ))
        t_valores.append(ax.text(
            pcts[i], y_linha, textos["valores"][i], transform=trans_valor, ha="left",
            va="center", fontsize=8.0, color=cor_txt, clip_on=False, gid=f"valor_{i}",
        ))
        t_pessoas.append(ax.text(
            _X_COL_PESSOAS_6_0, y_linha, textos["pessoas"][i], transform=trans_pessoas,
            ha="right", va="center", fontsize=8.0, color=cor_txt, clip_on=False,
            gid=f"pessoas_{i}",
        ))

    larg_rotulo = max(caixa(t).width for t in t_rotulos)
    larg_pessoas = max(caixa(t).width for t in [*t_pessoas, t_pes_cab])
    larg_valor = max(caixa(t).width for t in t_valores)
    esq = _MARGEM_X_6_0 + larg_rotulo + fx(5.0 / 72.0) + fx(0.02)
    dir_ = _X_COL_PESSOAS_6_0 - larg_pessoas - fx(0.15) - larg_valor - fx(3.0 / 72.0 + 0.05)
    topo = min(caixa(t_cab).y0, caixa(t_pes_cab).y0) - fy(0.10)
    base = caixa(t_nota).y1 + fy(0.42)
    if dir_ - esq <= 0 or topo - base <= 0:
        raise ValueError("Sem espaço para a área de dados; aumente a figura.")
    ax.set_position((esq, base, dir_ - esq, topo - base))

    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(-0.6, 2.6)
    ax.set_yticks([])
    ax.set_xticks(list(_TICKS_X_6_0))
    ax.set_xticklabels([f"{t}%" for t in _TICKS_X_6_0], fontsize=8.0, color=cor_txt)
    ax.tick_params(axis="x", length=3, width=0.6, color=config.COR_CINZA_BASE, pad=3)
    ax.grid(False)
    aplicar_range_frame(ax, x_bounds=(0.0, 100.0), y_bounds=None, offset_pts=3.0)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.spines["bottom"].set_color(config.COR_CINZA_BASE)

    verificar_dados_criterios_equipamento_6_0(fig, ax, df_linhas)
    verificar_texto_figura(fig)
    return fig, textos["titulo_corrido"]


def montar_metadados_barras_criterios_equipamento_6_0(df_linhas: pd.DataFrame) -> tuple[str, str]:
    """Monta legenda e texto alternativo da figura das três regras de contagem."""
    textos = _textos_criterios_equipamento_6_0(df_linhas)
    n = [_fmt_int(int(v)) for v in df_linhas["n_espacos"]]
    v = textos["valores"]
    p = textos["pessoas"]
    lim = textos["lim_800"]
    legenda = (
        f"Parcela da população a mais de {lim} m, em linha reta, de uma praça ou parque "
        "mapeado no OpenStreetMap, segundo três regras de contagem de espaços: todos; "
        "aqueles com ao menos um tipo de equipamento mapeado; e aqueles com dois ou mais "
        f"tipos. Base: {textos['pop_base']} pessoas em {textos['n_setores']} setores "
        "urbanos com moradores. A ausência de registro de equipamento no OpenStreetMap "
        "não implica ausência de equipamento."
    )
    alt = (
        "Três barras horizontais, em eixo de 0% a 100%, com a parcela da população a mais de "
        f"{lim} m, em linha reta, do espaço mais próximo que atende ao critério. "
        f"Considerando todas as {n[0]} praças e parques mapeados, a parcela é {v[0]} "
        f"({p[0]} pessoas). Considerando os {n[1]} espaços com ao menos um tipo de "
        f"equipamento mapeado, é {v[1]} ({p[1]} pessoas). Considerando os {n[2]} espaços "
        f"com dois ou mais tipos de equipamento mapeado, é {v[2]} ({p[2]} pessoas). "
        f"Base: {textos['pop_base']} pessoas em {textos['n_setores']} setores urbanos com "
        "moradores."
    )
    for texto in (legenda, alt):
        _checar_palavras_proibidas_6_0(texto)
    if textos["titulo_corrido"] in alt or "passa de" in alt:
        raise AssertionError("O texto alternativo não deve repetir o título.")
    return legenda, alt


ROTULOS_TIPOS_EQUIPAMENTO_6_0: dict[str, str] = {
    "infantil": "Parque infantil",
    "esporte": "Quadra, campo ou equipamento de ginástica",
    "permanencia": "Banco",
    "iluminacao": "Iluminação",
}
ROTULOS_PORTES_6_0: dict[str, str] = {
    "Local": "Local",
    "de Bairro": "De bairro",
    "Parque": "Parque",
}
_PORTE_TOTAL_6_0 = "Total"
_PORTE_MAIOR_6_0 = next(
    p for p, (_, lim_sup) in config.PORTES_ESPACOS_M2.items() if math.isinf(lim_sup)
)
_COLUNAS_PRESENCA_6_0: tuple[str, ...] = (
    "categoria", "porte", "n_espacos", "n_com", "percentual",
)
# Escala fixa em um só matiz verde; o extremo claro não é branco para distinguir 0% do fundo.
ESCALA_MAX_PCT_HEATMAP_6_0 = 50.0
_VALORES_CHAVE_6_0: tuple[int, ...] = (0, 10, 20, 30, 40, 50)
_CORES_TEXTO_CELULA_6_0: tuple[str, str] = ("#000000", "#ffffff")
_CONTRASTE_MIN_6_0 = 4.5


def validar_tabela_presenca_6_0(df_presenca: pd.DataFrame) -> None:
    """Rejeita tabela de presença por porte incompleta ou incoerente (KeyError ou ValueError)."""
    faltam = [c for c in _COLUNAS_PRESENCA_6_0 if c not in df_presenca.columns]
    if faltam:
        raise KeyError(f"Colunas ausentes na tabela de presença: {faltam}")
    if set(ROTULOS_TIPOS_EQUIPAMENTO_6_0) != set(config.CATEGORIAS_EQUIPAMENTOS):
        raise ValueError("Rótulos de tipo não correspondem às categorias de config.")
    if list(ROTULOS_PORTES_6_0) != list(config.PORTES_ESPACOS_M2):
        raise ValueError("Rótulos de porte não correspondem aos portes de config.")
    portes = [*config.PORTES_ESPACOS_M2, _PORTE_TOTAL_6_0]
    esperado = {(c, p) for c in config.CATEGORIAS_EQUIPAMENTOS for p in portes}
    pares = list(
        zip(df_presenca["categoria"].astype(str), df_presenca["porte"].astype(str), strict=True)
    )
    if len(pares) != len(esperado) or set(pares) != esperado:
        raise ValueError("A tabela precisa de uma linha por tipo e porte, mais o total.")
    if df_presenca[["n_espacos", "n_com", "percentual"]].isna().any().any():
        raise ValueError("A tabela de presença contém valores nulos.")
    n_esp = df_presenca["n_espacos"].to_numpy(dtype=float)
    n_com = df_presenca["n_com"].to_numpy(dtype=float)
    if (n_esp <= 0).any() or (n_com < 0).any() or (n_com > n_esp).any():
        raise ValueError("Contagens fora de 0 <= n_com <= n_espacos, com n_espacos > 0.")
    if not (np.array_equal(np.round(n_esp), n_esp) and np.array_equal(np.round(n_com), n_com)):
        raise ValueError("Contagens precisam ser inteiras.")
    pct_tab = df_presenca["percentual"].to_numpy(dtype=float)
    if not np.allclose(pct_tab, 100.0 * n_com / n_esp, rtol=0.0, atol=1e-9):
        raise ValueError("Percentual diferente de n_com / n_espacos x 100.")
    base = df_presenca.assign(
        categoria=df_presenca["categoria"].astype(str), porte=df_presenca["porte"].astype(str)
    )
    piv_n = base.pivot(index="categoria", columns="porte", values="n_espacos").astype(int)
    piv_c = base.pivot(index="categoria", columns="porte", values="n_com").astype(int)
    for p in portes:
        if piv_n[p].nunique() != 1:
            raise ValueError(f"O N de espaços do porte '{p}' varia entre tipos.")
    portes_base = list(config.PORTES_ESPACOS_M2)
    if (piv_n[portes_base].sum(axis=1) != piv_n[_PORTE_TOTAL_6_0]).any():
        raise ValueError("Os N por porte não somam o N do total.")
    if (piv_c[portes_base].sum(axis=1) != piv_c[_PORTE_TOTAL_6_0]).any():
        raise ValueError("As contagens por porte não somam a contagem do total.")


def _tabela_larga_6_0(
    df_presenca: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    validar_tabela_presenca_6_0(df_presenca)
    base = df_presenca.assign(
        categoria=df_presenca["categoria"].astype(str), porte=df_presenca["porte"].astype(str)
    )
    colunas = [*config.PORTES_ESPACOS_M2, _PORTE_TOTAL_6_0]
    linhas = list(config.CATEGORIAS_EQUIPAMENTOS)
    pct = base.pivot(index="categoria", columns="porte", values="percentual").astype(float)
    n_com = base.pivot(index="categoria", columns="porte", values="n_com").astype(int)
    n_esp = base.pivot(index="categoria", columns="porte", values="n_espacos").astype(int)
    return (
        pct.loc[linhas, colunas],
        n_com.loc[linhas, colunas],
        n_esp.loc[linhas, colunas],
    )


def ordenar_tipos_6_0(df_presenca: pd.DataFrame) -> list[str]:
    """Tipos em ordem decrescente do percentual no total; empate pela ordem de config."""
    _, n_com, _ = _tabela_larga_6_0(df_presenca)
    pos = {c: i for i, c in enumerate(config.CATEGORIAS_EQUIPAMENTOS)}
    # Todo o total tem o mesmo N, então ordenar pela contagem inteira equivale ao percentual
    # e evita empates desfeitos por arredondamento.
    return sorted(
        config.CATEGORIAS_EQUIPAMENTOS,
        key=lambda c: (-int(n_com.loc[c, _PORTE_TOTAL_6_0]), pos[c]),
    )


def contar_maximo_parque_6_0(df_presenca: pd.DataFrame) -> tuple[int, int]:
    """Conta os tipos cujo maior percentual entre os portes (sem o total) está no maior porte.

    Retorna ``(n_unico, n_empate)``: tipos em que o maior porte é o único máximo e tipos em
    que ele empata com ao menos um outro porte no máximo.
    """
    _, n_com, n_esp = _tabela_larga_6_0(df_presenca)
    n_unico = n_empate = 0
    for cat in config.CATEGORIAS_EQUIPAMENTOS:
        fracoes = {
            p: (int(n_com.loc[cat, p]), int(n_esp.loc[cat, p])) for p in config.PORTES_ESPACOS_M2
        }
        c_ref, n_ref = fracoes[_PORTE_MAIOR_6_0]
        # Produto cruzado de inteiros: comparação exata das frações, sem tolerância.
        acima = [p for p, (c, n) in fracoes.items() if c * n_ref > c_ref * n]
        iguais = [
            p for p, (c, n) in fracoes.items() if p != _PORTE_MAIOR_6_0 and c * n_ref == c_ref * n
        ]
        if acima:
            continue
        if iguais:
            n_empate += 1
        else:
            n_unico += 1
    return n_unico, n_empate


def titulo_heatmap_6_0(n_unico: int, n_empate: int, n_tipos: int) -> str:
    """Título de ação a partir das contagens de tipos com máximo no maior grupo de tamanho."""
    if n_unico < 0 or n_empate < 0 or n_unico + n_empate > n_tipos or n_tipos <= 0:
        raise ValueError("Contagens incoerentes para o título.")
    fbr = proximidade.formatar_numero_br
    faixa_maior = _faixa_area_6_0(*config.PORTES_ESPACOS_M2[_PORTE_MAIOR_6_0])
    maior = f"os espaços de {faixa_maior}"
    tipos = f"{fbr(n_tipos, 0)} tipos de equipamento mapeado"
    alvo = f"a maior proporção de espaços com o tipo está entre {maior}"
    empate = (
        f"{maior} empatam com ao menos um outro grupo de tamanho na maior proporção "
        "de espaços com o tipo"
    )
    if n_empate == 0:
        if n_unico == n_tipos:
            return f"Em todos os {tipos}, {alvo}"
        if n_unico == 0:
            return f"Em nenhum dos {tipos} {alvo}"
        return f"Em {fbr(n_unico, 0)} dos {tipos}, {alvo}"
    if n_unico == 0 and n_empate == n_tipos:
        return f"Em todos os {tipos}, {empate}"
    alvo_so = alvo.replace("está entre", "está apenas entre")
    if n_unico == 0:
        return f"Em nenhum dos {tipos} {alvo_so}; em {fbr(n_empate, 0)}, {empate}"
    return f"Em {fbr(n_unico, 0)} dos {tipos}, {alvo_so}; em {fbr(n_empate, 0)}, {empate}"


def cor_celula_6_0(pct: float) -> str:
    """Cor da célula: um só matiz verde, escala fixa linear de 0% ao máximo da escala."""
    valor = float(pct)
    if not 0.0 <= valor <= ESCALA_MAX_PCT_HEATMAP_6_0:
        raise ValueError(
            f"Percentual fora da escala fixa [0, {ESCALA_MAX_PCT_HEATMAP_6_0:g}]: {pct}"
        )
    t = valor / ESCALA_MAX_PCT_HEATMAP_6_0
    c0 = mpl.colors.to_rgb(config.COR_HEATMAP_EQUIP_MIN)
    c1 = mpl.colors.to_rgb(config.COR_HEATMAP_EQUIP_MAX)
    rgb = tuple(a + (b - a) * t for a, b in zip(c0, c1, strict=True))
    return mpl.colors.to_hex(rgb)


def _luminancia_6_0(cor: str) -> float:
    def canal(v: float) -> float:
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4

    r, g, b = mpl.colors.to_rgb(cor)
    return 0.2126 * canal(r) + 0.7152 * canal(g) + 0.0722 * canal(b)


def razao_contraste_6_0(cor_a: str, cor_b: str) -> float:
    """Razão de contraste (WCAG 2) entre duas cores."""
    clara, escura = sorted((_luminancia_6_0(cor_a), _luminancia_6_0(cor_b)), reverse=True)
    return (clara + 0.05) / (escura + 0.05)


def cor_texto_celula_6_0(cor_fundo: str) -> str:
    """Preto ou branco, o de maior contraste; erro se o contraste ficar abaixo de 4,5:1."""
    melhor = max(_CORES_TEXTO_CELULA_6_0, key=lambda c: razao_contraste_6_0(c, cor_fundo))
    if razao_contraste_6_0(melhor, cor_fundo) < _CONTRASTE_MIN_6_0:
        raise ValueError(f"Contraste insuficiente sobre {cor_fundo}.")
    return melhor


def _faixa_area_6_0(lim_inf: float, lim_sup: float) -> str:
    fbr = proximidade.formatar_numero_br
    if math.isinf(lim_sup):
        return f"{fbr(lim_inf, 0)} m² ou mais"
    return f"{fbr(lim_inf, 0)} a menos de {fbr(lim_sup, 0)} m²"


def _textos_heatmap_presenca_6_0(df_presenca: pd.DataFrame) -> dict[str, Any]:
    fbr = proximidade.formatar_numero_br
    pct, n_com, n_esp = _tabela_larga_6_0(df_presenca)
    ordem = ordenar_tipos_6_0(df_presenca)
    portes = list(config.PORTES_ESPACOS_M2)
    colunas = [*portes, _PORTE_TOTAL_6_0]
    n_unico, n_empate = contar_maximo_parque_6_0(df_presenca)
    titulo_corrido = titulo_heatmap_6_0(n_unico, n_empate, len(ordem))
    n_por_coluna = {p: int(n_esp[p].iloc[0]) for p in colunas}
    faixas = {p: _faixa_area_6_0(*config.PORTES_ESPACOS_M2[p]) for p in portes}
    celulas = {
        (c, p): (
            f"{fbr(float(pct.loc[c, p]), 1)}%",
            f"{fbr(int(n_com.loc[c, p]), 0)} de {fbr(int(n_esp.loc[c, p]), 0)}",
        )
        for c in ordem
        for p in colunas
    }
    buffer_s = fbr(config.BUFFER_EQUIPAMENTOS_M)
    nota_corrida = (
        "Um espaço pode ter mais de um tipo, por isso as linhas não se somam; quadra com "
        "iluminação mapeada contabiliza dois tipos. Considera-se o equipamento no interior do "
        f"espaço ou a até {buffer_s} m de sua borda (iluminação: apenas no interior). Os limites "
        "de tamanho são convenções do trabalho. A ausência de registro no OpenStreetMap não "
        "implica ausência de equipamento."
    )
    n_total = fbr(n_por_coluna[_PORTE_TOTAL_6_0], 0)
    cab_col = {
        **{p: _quebrar_linhas_6_0(faixas[p], 17) for p in portes},
        _PORTE_TOTAL_6_0: "Todos os espaços",
    }
    return {
        "ordem": ordem,
        "colunas": colunas,
        "pct": {(c, p): float(pct.loc[c, p]) for c in ordem for p in colunas},
        "celulas": celulas,
        "n_unico": n_unico,
        "n_empate": n_empate,
        "titulo_corrido": titulo_corrido,
        "titulo": _quebrar_linhas_6_0(titulo_corrido, 80),
        "subtitulo": f"Base: {n_total} praças e parques mapeados no OpenStreetMap",
        "rotulos_linhas": [
            _quebrar_linhas_6_0(ROTULOS_TIPOS_EQUIPAMENTO_6_0[c], 26) for c in ordem
        ],
        "cab_rotulos": "Tipo de equipamento mapeado",
        "cab_grupo_tamanho": "Tamanho do espaço (área)",
        "faixas": faixas,
        "cab_col": cab_col,
        "cab_n": {
            p: f"{fbr(n, 0)} {'espaço' if n == 1 else 'espaços'}" for p, n in n_por_coluna.items()
        },
        "n_total": n_total,
        "chave_titulo": "Proporção dos espaços da coluna que têm o tipo de equipamento mapeado",
        "chave_valores": [f"{fbr(v, 0)}%" for v in _VALORES_CHAVE_6_0],
        "nota_corrida": nota_corrida,
        "rodape": (
            f"Fonte: OpenStreetMap, {config.OSM_SNAPSHOT[:10]}. "
            "Variável: área do espaço em m²."
        ),
    }


def verificar_dados_heatmap_presenca_6_0(fig: Figure, df_presenca: pd.DataFrame) -> None:
    """Confere, sem imprimir, cores, textos, ordem, cabeçalhos e título contra a tabela."""
    fbr = proximidade.formatar_numero_br
    tx = _textos_heatmap_presenca_6_0(df_presenca)
    pct, n_com, n_esp = _tabela_larga_6_0(df_presenca)
    textos = {t.get_gid(): t for t in fig.texts if t.get_gid()}
    artistas = {a.get_gid(): a for a in fig.artists if a.get_gid()}
    portes = list(config.PORTES_ESPACOS_M2)
    colunas = [*portes, _PORTE_TOTAL_6_0]

    pos = {c: i for i, c in enumerate(config.CATEGORIAS_EQUIPAMENTOS)}
    ordem = sorted(
        config.CATEGORIAS_EQUIPAMENTOS,
        key=lambda c: (-float(pct.loc[c, _PORTE_TOTAL_6_0]), pos[c]),
    )
    if tx["ordem"] != ordem:
        raise AssertionError(f"Ordem das linhas {tx['ordem']} difere da esperada {ordem}.")
    ys = [textos[f"rotulo_{c}"].get_position()[1] for c in ordem]
    if any(a <= b for a, b in zip(ys, ys[1:], strict=False)):
        raise AssertionError("As linhas não descem na ordem do percentual do total.")
    for c in ordem:
        if textos[f"rotulo_{c}"].get_text().replace("\n", " ") != ROTULOS_TIPOS_EQUIPAMENTO_6_0[c]:
            raise AssertionError(f"Rótulo da linha '{c}' incorreto.")

    c0 = mpl.colors.to_rgb(config.COR_HEATMAP_EQUIP_MIN)
    c1 = mpl.colors.to_rgb(config.COR_HEATMAP_EQUIP_MAX)
    extremos = (cor_celula_6_0(0.0), cor_celula_6_0(ESCALA_MAX_PCT_HEATMAP_6_0))
    if extremos != (config.COR_HEATMAP_EQUIP_MIN.lower(), config.COR_HEATMAP_EQUIP_MAX.lower()):
        raise AssertionError("Os extremos da escala não coincidem com as constantes de cor.")
    if textos["chave_titulo"].get_text() != tx["chave_titulo"]:
        raise AssertionError("Título da chave de cor incorreto.")
    lums, xs = [], []
    for k, v in enumerate(_VALORES_CHAVE_6_0):
        cx = artistas[f"chave_caixa_{k}"]
        cor = mpl.colors.to_hex(cx.get_facecolor())
        if cor != cor_celula_6_0(v):
            raise AssertionError(f"Caixa da chave de {v}% com cor {cor}.")
        if textos[f"chave_valor_{k}"].get_text() != f"{fbr(v, 0)}%":
            raise AssertionError(f"Número da chave de {v}% incorreto.")
        lums.append(_luminancia_6_0(cor))
        xs.append(cx.get_x())
    pares_lums = zip(lums, lums[1:], strict=False)
    pares_xs = zip(xs, xs[1:], strict=False)
    if any(a <= b for a, b in pares_lums) or any(a >= b for a, b in pares_xs):
        raise AssertionError("A chave precisa escurecer da esquerda para a direita.")

    for c in ordem:
        for p in colunas:
            v = float(pct.loc[c, p])
            if not 0.0 <= v <= ESCALA_MAX_PCT_HEATMAP_6_0:
                raise ValueError(
                    f"Percentual da célula ({c}, {p}) fora da escala fixa: {v}%."
                )
            t_escala = v / ESCALA_MAX_PCT_HEATMAP_6_0
            rgb_esp = tuple(a + (b - a) * t_escala for a, b in zip(c0, c1, strict=True))
            rgb = mpl.colors.to_rgb(artistas[f"celula_{c}_{p}"].get_facecolor())
            if max(abs(x - y) for x, y in zip(rgb, rgb_esp, strict=True)) > 0.5 / 255.0 + 1e-9:
                raise AssertionError(f"Cor da célula ({c}, {p}) não corresponde a {v}%.")
            t_pct, t_n = textos[f"pct_{c}_{p}"], textos[f"n_{c}_{p}"]
            if t_pct.get_text() != f"{fbr(v, 1)}%":
                raise AssertionError(f"Percentual da célula ({c}, {p}) incorreto.")
            n_txt = f"{fbr(int(n_com.loc[c, p]), 0)} de {fbr(int(n_esp.loc[c, p]), 0)}"
            if t_n.get_text() != n_txt:
                raise AssertionError(f"Contagem da célula ({c}, {p}) incorreta.")
            fundo = mpl.colors.to_hex(rgb)
            contrastes = {k: razao_contraste_6_0(k, fundo) for k in _CORES_TEXTO_CELULA_6_0}
            for t in (t_pct, t_n):
                cor_t = mpl.colors.to_hex(t.get_color())
                if cor_t not in contrastes or contrastes[cor_t] < _CONTRASTE_MIN_6_0:
                    raise AssertionError(f"Contraste insuficiente na célula ({c}, {p}).")
                if contrastes[cor_t] < max(contrastes.values()):
                    raise AssertionError(f"Cor de texto sem o maior contraste em ({c}, {p}).")

    if textos["cab_rotulos"].get_text() != "Tipo de equipamento mapeado":
        raise AssertionError("Cabeçalho das linhas incorreto.")
    if textos["cab_grupo_tamanho"].get_text() != "Tamanho do espaço (área)":
        raise AssertionError("Título de grupo das colunas de tamanho incorreto.")
    for p in colunas:
        n = int(n_esp[p].iloc[0])
        if textos[f"cab_n_{p}"].get_text() != f"{fbr(n, 0)} {'espaço' if n == 1 else 'espaços'}":
            raise AssertionError(f"N do cabeçalho de '{p}' incorreto.")
        cab_txt = textos[f"cab_col_{p}"].get_text()
        if p == _PORTE_TOTAL_6_0:
            if cab_txt != "Todos os espaços":
                raise AssertionError("Cabeçalho da coluna total incorreto.")
        else:
            if cab_txt.count("\n") > 1 or cab_txt.replace("\n", " ") != tx["faixas"][p]:
                raise AssertionError(f"Faixa do cabeçalho de '{p}' incorreta.")
    if sum(int(n_esp[p].iloc[0]) for p in portes) != int(n_esp[_PORTE_TOTAL_6_0].iloc[0]):
        raise AssertionError("Os N dos grupos de tamanho não somam o N do total.")
    cel_menor = artistas[f"celula_{ordem[0]}_{portes[0]}"]
    cel_maior = artistas[f"celula_{ordem[0]}_{portes[-1]}"]
    x_sep = float(artistas["separador_total"].get_xdata()[0])
    x_total = artistas[f"celula_{ordem[0]}_{_PORTE_TOTAL_6_0}"].get_x()
    if not cel_maior.get_x() + cel_maior.get_width() < x_sep < x_total:
        raise AssertionError("A coluna do total não está separada por espaço e linha.")
    linha_grp = artistas["linha_grupo_tamanho"]
    x_grp_ini, x_grp_fim = (float(x) for x in linha_grp.get_xdata())
    if (
        abs(x_grp_ini - cel_menor.get_x()) > 1e-6
        or abs(x_grp_fim - (cel_maior.get_x() + cel_maior.get_width())) > 1e-6
        or x_grp_fim >= x_sep
        or abs(float(linha_grp.get_linewidth()) - 0.6) > 1e-6
    ):
        raise AssertionError("Linha do grupo de tamanho não cobre exatamente as três colunas.")

    # Recontagem independente, com os percentuais da tabela em ponto flutuante.
    n_u = n_e = 0
    for c in config.CATEGORIAS_EQUIPAMENTOS:
        vals = [float(pct.loc[c, p]) for p in portes]
        v_maior = float(pct.loc[c, _PORTE_MAIOR_6_0])
        if v_maior == max(vals):
            if vals.count(v_maior) > 1:
                n_e += 1
            else:
                n_u += 1
    if (n_u, n_e) != (tx["n_unico"], tx["n_empate"]):
        raise AssertionError("A contagem do título difere da recontagem na tabela.")
    titulo_esp = _quebrar_linhas_6_0(titulo_heatmap_6_0(n_u, n_e, len(ordem)), 80)
    if textos["titulo"].get_text() != titulo_esp:
        raise AssertionError("O título não corresponde ao cálculo.")
    sub = textos["subtitulo"].get_text()
    if "\n" in sub or sub != tx["subtitulo"]:
        raise AssertionError("O subtítulo deve ter uma linha, com a base.")
    if textos["nota"].get_text().replace("\n", " ") != tx["nota_corrida"]:
        raise AssertionError("A nota de leitura difere do texto previsto.")
    if textos["nota"].get_text().count("\n") > 2 or "\n" in textos["rodape"].get_text():
        raise AssertionError("Nota com mais de três linhas ou rodapé com mais de uma.")
    for t in fig.texts:
        _checar_palavras_proibidas_6_0(t.get_text())
        if float(t.get_fontsize()) < 8.0:
            raise AssertionError(f"Corpo abaixo de 8 pt: '{t.get_text()}'")


def plotar_heatmap_presenca_6_0(df_presenca: pd.DataFrame) -> tuple[Figure, str]:
    """Desenha a grade tipo de equipamento x porte com a proporção de espaços que têm o tipo.

    ``df_presenca`` segue ``equipamentos.tabela_presenca_por_porte`` (inclui as linhas do
    total). Retorna a figura e o título.
    """
    aplicar_estilo_tufte()
    tx = _textos_heatmap_presenca_6_0(df_presenca)
    cor_txt = config.COR_CINZA_ESCURO
    largura = config.FIG_LARGURA_COLUNA_IN
    fig = plt.figure(figsize=(largura, 6.0))
    trans = fig.dpi_scale_trans
    renderer = fig.canvas.get_renderer()
    x0 = _MARGEM_X_6_0 * largura
    x_dir = _X_COL_PESSOAS_6_0 * largura

    def caixa(t: mpl.text.Text) -> Any:
        return t.get_window_extent(renderer=renderer).transformed(trans.inverted())

    def texto(x: float, y: float, s: str, gid: str, **kw: Any) -> mpl.text.Text:
        kw.setdefault("fontsize", 8.0)
        kw.setdefault("color", cor_txt)
        return fig.text(x, y, s, transform=trans, gid=gid, **kw)

    # Posições em polegadas a partir da base, porque a altura só se conhece ao chegar ao topo.
    t_rod = texto(x0, 0.10, tx["rodape"], "rodape", ha="left", va="bottom", fontstyle="italic")
    sonda = texto(x0, 0.0, tx["nota_corrida"], "sonda", fontstyle="italic")
    larg_letra = caixa(sonda).width / len(tx["nota_corrida"])
    sonda.remove()
    nota = _quebrar_linhas_6_0(tx["nota_corrida"], int(0.95 * (x_dir - x0) / larg_letra))
    if nota.count("\n") > 2:
        raise ValueError("A nota de leitura excede três linhas; encurte o texto.")
    t_nota = texto(
        x0, caixa(t_rod).y1 + 0.06, nota, "nota", ha="left", va="bottom", fontstyle="italic"
    )

    larg_cx, alt_cx = 0.32, 0.16
    y_val = caixa(t_nota).y1 + 0.18
    t_vals = [
        texto(x0 + (k + 0.5) * larg_cx, y_val, s, f"chave_valor_{k}", ha="center", va="bottom")
        for k, s in enumerate(tx["chave_valores"])
    ]
    y_cx = max(caixa(t).y1 for t in t_vals) + 0.03
    for k, v in enumerate(_VALORES_CHAVE_6_0):
        fig.add_artist(mpl.patches.Rectangle(
            (x0 + k * larg_cx, y_cx), larg_cx, alt_cx, transform=trans,
            facecolor=cor_celula_6_0(v), edgecolor="none", gid=f"chave_caixa_{k}",
        ))
    t_chave = texto(
        x0, y_cx + alt_cx + 0.04, tx["chave_titulo"], "chave_titulo", ha="left", va="bottom"
    )

    ordem, colunas = tx["ordem"], tx["colunas"]
    alt_linha = 0.46
    y_base = caixa(t_chave).y1 + 0.26
    y_topo = y_base + len(ordem) * alt_linha
    t_rot = [
        texto(
            x0, y_topo - (i + 0.5) * alt_linha, rot, f"rotulo_{cat}", ha="left", va="center",
            fontsize=8.5, multialignment="left",
        )
        for i, (cat, rot) in enumerate(zip(ordem, tx["rotulos_linhas"], strict=True))
    ]
    t_cab_rot = texto(x0, y_topo + 0.06, tx["cab_rotulos"], "cab_rotulos", ha="left", va="bottom")
    folga = 0.16
    x_cel = x0 + max(caixa(t).width for t in [*t_rot, t_cab_rot]) + 0.10
    larg_col = (x_dir - x_cel - folga) / len(colunas)
    x_col = {
        p: x_cel + j * larg_col + (folga if p == _PORTE_TOTAL_6_0 else 0.0)
        for j, p in enumerate(colunas)
    }
    for i, cat in enumerate(ordem):
        y_inf = y_topo - (i + 1) * alt_linha
        y_meio = y_inf + alt_linha / 2.0
        for p in colunas:
            cor = cor_celula_6_0(tx["pct"][(cat, p)])
            cor_t = cor_texto_celula_6_0(cor)
            fig.add_artist(mpl.patches.Rectangle(
                (x_col[p], y_inf), larg_col, alt_linha, transform=trans, facecolor=cor,
                edgecolor="#ffffff", linewidth=1.0, gid=f"celula_{cat}_{p}",
            ))
            x_meio = x_col[p] + larg_col / 2.0
            s_pct, s_n = tx["celulas"][(cat, p)]
            texto(
                x_meio, y_meio + 0.01, s_pct, f"pct_{cat}_{p}", ha="center", va="bottom",
                fontsize=9.0, color=cor_t,
            )
            texto(
                x_meio, y_meio - 0.01, s_n, f"n_{cat}_{p}", ha="center", va="top",
                fontstyle="italic", color=cor_t,
            )

    meio = {p: x_col[p] + larg_col / 2.0 for p in colunas}
    t_n = [
        texto(
            meio[p], y_topo + 0.06, tx["cab_n"][p], f"cab_n_{p}", ha="center", va="bottom",
            fontstyle="italic",
        )
        for p in colunas
    ]
    y_col = max(caixa(t).y1 for t in [*t_n, t_cab_rot]) + 0.03
    t_col = [
        texto(
            meio[p], y_col, tx["cab_col"][p], f"cab_col_{p}", ha="center", va="bottom",
            multialignment="center",
        )
        for p in colunas
    ]
    portes = list(config.PORTES_ESPACOS_M2)
    x_grp_ini = x_col[portes[0]]
    x_grp_fim = x_col[portes[-1]] + larg_col
    y_linha_grp = max(caixa(t).y1 for t in t_col[: len(portes)]) + 0.05
    fig.add_artist(mpl.lines.Line2D(
        [x_grp_ini, x_grp_fim], [y_linha_grp, y_linha_grp], transform=trans,
        color=config.COR_CINZA_BASE, linewidth=0.6, gid="linha_grupo_tamanho",
    ))
    t_grupo = texto(
        (x_grp_ini + x_grp_fim) / 2.0, y_linha_grp + 0.04, tx["cab_grupo_tamanho"],
        "cab_grupo_tamanho", ha="center", va="bottom", fontsize=8.5,
    )
    y_cab = max(caixa(t_grupo).y1, *(caixa(t).y1 for t in t_col))
    x_sep = x_col[_PORTE_TOTAL_6_0] - folga / 2.0
    fig.add_artist(mpl.lines.Line2D(
        [x_sep, x_sep], [y_base, y_cab], transform=trans, color=config.COR_CINZA_BASE,
        linewidth=0.6, gid="separador_total",
    ))
    t_sub = texto(
        x0, y_cab + 0.14, tx["subtitulo"], "subtitulo", ha="left", va="bottom",
        fontsize=8.5, fontstyle="italic",
    )
    t_tit = texto(
        x0, caixa(t_sub).y1 + 0.06, tx["titulo"], "titulo", ha="left", va="bottom", fontsize=9.5
    )
    fig.set_size_inches(largura, caixa(t_tit).y1 + 0.10)

    verificar_dados_heatmap_presenca_6_0(fig, df_presenca)
    verificar_texto_figura(fig)
    return fig, tx["titulo_corrido"]


def montar_metadados_heatmap_presenca_6_0(df_presenca: pd.DataFrame) -> tuple[str, str]:
    """Monta legenda formal e texto alternativo da grade de presença por porte."""
    fbr = proximidade.formatar_numero_br
    tx = _textos_heatmap_presenca_6_0(df_presenca)
    portes = list(config.PORTES_ESPACOS_M2)
    rotulos_col = {
        **{p: tx["faixas"][p] for p in portes},
        _PORTE_TOTAL_6_0: "todos os espaços",
    }
    tipos = "; ".join(
        ROTULOS_TIPOS_EQUIPAMENTO_6_0[c].lower() for c in config.CATEGORIAS_EQUIPAMENTOS
    )
    faixas = "; ".join(tx["faixas"][p] for p in portes)
    legenda = (
        "Proporção de praças e parques mapeados no OpenStreetMap que têm cada tipo de "
        f"equipamento mapeado ({tipos}), por faixa de área do espaço ({faixas}), "
        f"e no conjunto dos {tx['n_total']} espaços. Um espaço pode ter mais de um tipo. "
        "A ausência de registro no OpenStreetMap não implica ausência de equipamento."
    )
    linhas = []
    for c in tx["ordem"]:
        partes = [
            f"{rotulos_col[p]}: {tx['celulas'][(c, p)][0]} ({tx['celulas'][(c, p)][1]})"
            for p in tx["colunas"]
        ]
        linhas.append(f"{ROTULOS_TIPOS_EQUIPAMENTO_6_0[c]} — {'; '.join(partes)}.")
    alt = (
        f"Grade em tons de um único verde, com {fbr(len(tx['ordem']), 0)} linhas, uma por tipo "
        f"de equipamento mapeado, e {fbr(len(tx['colunas']), 0)} colunas: "
        f"{fbr(len(portes), 0)} grupos de tamanho por área ({faixas}) e a coluna de todos os "
        "espaços. Quanto mais escura a célula, maior a proporção, em escala fixa de "
        f"{tx['chave_valores'][0]} a {tx['chave_valores'][-1]}. " + " ".join(linhas)
    )
    for texto in (legenda, alt):
        _checar_palavras_proibidas_6_0(texto)
    faixa_maior = tx["faixas"][_PORTE_MAIOR_6_0]
    entre_maior = f"entre os espaços de {faixa_maior}"
    if tx["titulo_corrido"] in alt or entre_maior in alt or "empatam" in alt:
        raise AssertionError("O texto alternativo não deve repetir o título.")
    return legenda, alt
