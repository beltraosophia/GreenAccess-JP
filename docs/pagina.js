(() => {
    "use strict";

    const SECAO_POR_PREFIXO = {
        "1.0": "metodo",
        "2.0": "metodo",
        "3.0": "proximidade",
        "4.0": "proximidade",
        "5.0": "renda",
        "6.0": "equipamentos",
    };

    const fmtInt = new Intl.NumberFormat("pt-BR", {
        maximumFractionDigits: 0,
    });

    const fmtPct = new Intl.NumberFormat("pt-BR", {
        minimumFractionDigits: 1,
        maximumFractionDigits: 1,
    });

    const fmtMoeda = new Intl.NumberFormat("pt-BR", {
        style: "currency",
        currency: "BRL",
    });

    const fmtData = new Intl.DateTimeFormat("pt-BR", {
        dateStyle: "long",
        timeZone: "UTC",
    });

    function calcPct(numerador, denominador) {
        if (!denominador) {
            return "—";
        }
        return `${fmtPct.format((numerador / denominador) * 100)}%`;
    }

    function formatarBase(pessoas, setores) {
        return `de ${fmtInt.format(pessoas)} pessoas em ${fmtInt.format(setores)} setores`;
    }

    function formatarRenda(valor) {
        if (valor === null || valor === undefined || Number.isNaN(Number(valor))) {
            return "sem dado de renda";
        }
        return fmtMoeda.format(Number(valor));
    }

    function formatarQuintil(quintil) {
        if (quintil === null || quintil === undefined) {
            return "sem dado de renda";
        }
        return `${fmtInt.format(quintil)}º quintil`;
    }

    function formatarDataIso(iso) {
        if (!iso) {
            return "—";
        }
        const data = new Date(iso);
        if (Number.isNaN(data.getTime())) {
            return "—";
        }
        return fmtData.format(data);
    }

    function rotuloFaixaEtaria(chave, sufixo) {
        const digitos = chave.match(/\d+/g);
        if (!digitos) {
            return chave;
        }
        if (digitos.length === 1) {
            return `${fmtInt.format(Number(digitos[0]))} ${sufixo}`;
        }
        return `${fmtInt.format(Number(digitos[0]))} a ${fmtInt.format(Number(digitos[1]))} anos`;
    }

    function criarCelula(texto, ehNumerica = false) {
        const td = document.createElement("td");
        if (ehNumerica) {
            td.className = "num";
        }
        td.textContent = texto;
        return td;
    }

    function adicionarLinha(tbody, celulas) {
        const tr = document.createElement("tr");
        for (const celula of celulas) {
            tr.appendChild(celula);
        }
        tbody.appendChild(tr);
    }

    function preencherMarcadores(valores) {
        const elementos = document.querySelectorAll("[data-valor]");
        for (const el of elementos) {
            const chave = el.getAttribute("data-valor");
            if (Object.prototype.hasOwnProperty.call(valores, chave)) {
                el.textContent = valores[chave];
            }
        }
    }

    function construirMapaValores(resumo) {
        const { base, faixas, acima, recortes, renda, equipamentos, convencoes } = resumo;
        const [limiarCurto, limiarLongo] = convencoes.limiares_m;
        const totalPessoas = base.pessoas;
        const baseRenda = renda.cobertura.base_renda;
        const sigiloRenda = renda.cobertura.sigilo_renda;
        const semMoradoresRenda = renda.cobertura.sem_moradores;
        const quintisOrdenados = [...renda.quintis].sort((a, b) => a.quintil - b.quintil);
        const qPrimeiro = quintisOrdenados[0];
        const qSegundo = quintisOrdenados[1];
        const qPenultimo = quintisOrdenados[quintisOrdenados.length - 2];
        const qUltimo = quintisOrdenados[quintisOrdenados.length - 1];
        const matriz = renda.matriz_2x2;
        const leituras = equipamentos.leituras;

        const labelCurto = `${fmtInt.format(limiarCurto)} m`;
        const labelLongo = `${fmtInt.format(limiarLongo)} m`;

        return {
            "conv.limiar_curto": labelCurto,
            "conv.limiar_longo": labelLongo,
            "conv.area_minima": `${fmtInt.format(convencoes.area_minima_m2)} m²`,
            "conv.faixa_equipamentos": `${fmtInt.format(convencoes.faixa_equipamentos_m)} m`,
            "conv.faixas_area": convencoes.faixas_area.map((f) => f.rotulo).join("; "),

            "base.pessoas": fmtInt.format(base.pessoas),
            "base.setores_com_moradores": fmtInt.format(base.setores_com_moradores),
            "base.setores_urbanos": fmtInt.format(base.setores_urbanos),
            "base.setores_sem_moradores": fmtInt.format(base.setores_sem_moradores),
            "base.espacos": fmtInt.format(base.espacos),
            "base.data_osm": formatarDataIso(base.data_referencia_osm),
            "base.frase": formatarBase(base.pessoas, base.setores_com_moradores),

            "faixas.ate_curto.pct": calcPct(faixas.ate_400.pessoas, totalPessoas),
            "faixas.ate_curto.pessoas": fmtInt.format(faixas.ate_400.pessoas),
            "faixas.ate_curto.setores": fmtInt.format(faixas.ate_400.setores),
            "faixas.intermediaria.pct": calcPct(faixas["400_800"].pessoas, totalPessoas),
            "faixas.intermediaria.pessoas": fmtInt.format(faixas["400_800"].pessoas),
            "faixas.intermediaria.setores": fmtInt.format(faixas["400_800"].setores),
            "faixas.acima_longo.pct": calcPct(faixas.acima_800.pessoas, totalPessoas),
            "faixas.acima_longo.pessoas": fmtInt.format(faixas.acima_800.pessoas),
            "faixas.acima_longo.setores": fmtInt.format(faixas.acima_800.setores),

            "acima.curto.pct": calcPct(acima["400"].pessoas, totalPessoas),
            "acima.curto.pessoas": fmtInt.format(acima["400"].pessoas),
            "acima.longo.pct": calcPct(acima["800"].pessoas, totalPessoas),
            "acima.longo.pessoas": fmtInt.format(acima["800"].pessoas),

            "recortes.fcu.pct_curto": calcPct(recortes.fcu.pessoas_acima_400, recortes.fcu.pessoas_base),
            "recortes.fcu.pct_longo": calcPct(recortes.fcu.pessoas_acima_800, recortes.fcu.pessoas_base),
            "recortes.fcu.base": formatarBase(recortes.fcu.pessoas_base, recortes.fcu.setores),
            "recortes.demais.pct_curto": calcPct(
                recortes.demais_setores_urbanos.pessoas_acima_400,
                recortes.demais_setores_urbanos.pessoas_base
            ),
            "recortes.demais.pct_longo": calcPct(
                recortes.demais_setores_urbanos.pessoas_acima_800,
                recortes.demais_setores_urbanos.pessoas_base
            ),
            "recortes.demais.base": formatarBase(
                recortes.demais_setores_urbanos.pessoas_base,
                recortes.demais_setores_urbanos.setores
            ),
            "recortes.criancas.pct_longo": calcPct(
                recortes.idade_0_14.pessoas_acima_800,
                recortes.idade_0_14.pessoas_base
            ),
            "recortes.criancas.base": formatarBase(
                recortes.idade_0_14.pessoas_base,
                recortes.idade_0_14.setores
            ),
            "recortes.idosos.pct_longo": calcPct(
                recortes.idade_60_mais.pessoas_acima_800,
                recortes.idade_60_mais.pessoas_base
            ),
            "recortes.idosos.base": formatarBase(
                recortes.idade_60_mais.pessoas_base,
                recortes.idade_60_mais.setores
            ),

            "renda.base_pessoas": fmtInt.format(baseRenda.pessoas),
            "renda.base_setores": fmtInt.format(baseRenda.setores),
            "renda.base_frase": formatarBase(baseRenda.pessoas, baseRenda.setores),
            "renda.sigilo_setores": fmtInt.format(sigiloRenda.setores),
            "renda.sigilo_pessoas": fmtInt.format(sigiloRenda.pessoas),
            "renda.sem_moradores_setores": fmtInt.format(semMoradoresRenda.setores),
            "renda.mediana": formatarRenda(renda.mediana_ponderada),
            "renda.q_primeiro.pct_longo": calcPct(qPrimeiro.pessoas_acima_800, qPrimeiro.pessoas),
            "renda.q_segundo.pct_longo": calcPct(qSegundo.pessoas_acima_800, qSegundo.pessoas),
            "renda.q_penultimo.pct_longo": calcPct(qPenultimo.pessoas_acima_800, qPenultimo.pessoas),
            "renda.q_ultimo.pct_longo": calcPct(qUltimo.pessoas_acima_800, qUltimo.pessoas),
            "renda.matriz.abaixo_acima_pessoas": fmtInt.format(matriz.abaixo_mediana_acima_800.pessoas),
            "renda.matriz.abaixo_acima_setores": fmtInt.format(matriz.abaixo_mediana_acima_800.setores),
            "renda.matriz.abaixo_acima_pct": calcPct(
                matriz.abaixo_mediana_acima_800.pessoas,
                baseRenda.pessoas
            ),
            "renda.matriz.acima_acima_pessoas": fmtInt.format(matriz.mediana_ou_acima_acima_800.pessoas),
            "renda.matriz.acima_acima_setores": fmtInt.format(matriz.mediana_ou_acima_acima_800.setores),
            "renda.matriz.acima_acima_pct": calcPct(
                matriz.mediana_ou_acima_acima_800.pessoas,
                baseRenda.pessoas
            ),

            "equip.ao_menos_um.espacos": fmtInt.format(equipamentos.espacos_com_ao_menos_1_tipo),
            "equip.ao_menos_um.pct_espacos": calcPct(
                equipamentos.espacos_com_ao_menos_1_tipo,
                base.espacos
            ),
            "equip.dois_ou_mais.espacos": fmtInt.format(equipamentos.espacos_com_2_ou_mais_tipos),
            "equip.dois_ou_mais.pct_espacos": calcPct(
                equipamentos.espacos_com_2_ou_mais_tipos,
                base.espacos
            ),
            "equip.leitura_um.pct_longo": calcPct(leituras.ao_menos_1_tipo.pessoas_acima_800, totalPessoas),
            "equip.leitura_um.pessoas_longo": fmtInt.format(leituras.ao_menos_1_tipo.pessoas_acima_800),
            "equip.leitura_dois.pct_longo": calcPct(
                leituras.dois_ou_mais_tipos.pessoas_acima_800,
                totalPessoas
            ),
            "equip.leitura_dois.pessoas_longo": fmtInt.format(
                leituras.dois_ou_mais_tipos.pessoas_acima_800
            ),
        };
    }

    function preencherTabelas(resumo) {
        const { base, faixas, recortes, renda, equipamentos, convencoes } = resumo;
        const [limiarCurto, limiarLongo] = convencoes.limiares_m;
        const labelCurto = `${fmtInt.format(limiarCurto)} m`;
        const labelLongo = `${fmtInt.format(limiarLongo)} m`;

        const tbodyFaixas = document.getElementById("tbody-faixas");
        if (tbodyFaixas) {
            const linhasFaixas = [
                [`Até ${labelCurto}`, faixas.ate_400],
                [`${labelCurto} a ${labelLongo}`, faixas["400_800"]],
                [`Acima de ${labelLongo}`, faixas.acima_800],
            ];
            for (const [rotulo, item] of linhasFaixas) {
                adicionarLinha(tbodyFaixas, [
                    criarCelula(rotulo),
                    criarCelula(fmtInt.format(item.pessoas), true),
                    criarCelula(calcPct(item.pessoas, base.pessoas), true),
                    criarCelula(fmtInt.format(item.setores), true),
                ]);
            }
        }

        const tbodyRecortes = document.getElementById("tbody-recortes");
        if (tbodyRecortes) {
            const linhasRecortes = [
                ["Favelas e Comunidades Urbanas", recortes.fcu],
                ["Demais setores urbanos", recortes.demais_setores_urbanos],
                [rotuloFaixaEtaria("idade_0_14", "anos"), recortes.idade_0_14],
                [rotuloFaixaEtaria("idade_60_mais", "anos ou mais"), recortes.idade_60_mais],
            ];
            for (const [rotulo, item] of linhasRecortes) {
                adicionarLinha(tbodyRecortes, [
                    criarCelula(rotulo),
                    criarCelula(formatarBase(item.pessoas_base, item.setores)),
                    criarCelula(
                        `${calcPct(item.pessoas_acima_400, item.pessoas_base)} (${fmtInt.format(item.pessoas_acima_400)})`,
                        true
                    ),
                    criarCelula(
                        `${calcPct(item.pessoas_acima_800, item.pessoas_base)} (${fmtInt.format(item.pessoas_acima_800)})`,
                        true
                    ),
                ]);
            }
        }

        const tbodyQuintis = document.getElementById("tbody-quintis");
        if (tbodyQuintis) {
            for (const q of renda.quintis) {
                const faixaRenda = `${formatarRenda(q.renda_min)} a ${formatarRenda(q.renda_max)}`;
                adicionarLinha(tbodyQuintis, [
                    criarCelula(formatarQuintil(q.quintil)),
                    criarCelula(faixaRenda),
                    criarCelula(formatarBase(q.pessoas, q.setores)),
                    criarCelula(calcPct(q.pessoas_acima_400, q.pessoas), true),
                    criarCelula(calcPct(q.pessoas_acima_800, q.pessoas), true),
                ]);
            }
        }

        const tbodyMatriz = document.getElementById("tbody-matriz-renda");
        if (tbodyMatriz) {
            const baseRendaPessoas = renda.cobertura.base_renda.pessoas;
            const m = renda.matriz_2x2;
            const linhasMatriz = [
                [`Abaixo da mediana × até ${labelLongo}`, m.abaixo_mediana_ate_800],
                [`Abaixo da mediana × acima de ${labelLongo}`, m.abaixo_mediana_acima_800],
                [`Na mediana ou acima × até ${labelLongo}`, m.mediana_ou_acima_ate_800],
                [`Na mediana ou acima × acima de ${labelLongo}`, m.mediana_ou_acima_acima_800],
            ];
            for (const [rotulo, item] of linhasMatriz) {
                adicionarLinha(tbodyMatriz, [
                    criarCelula(rotulo),
                    criarCelula(fmtInt.format(item.pessoas), true),
                    criarCelula(calcPct(item.pessoas, baseRendaPessoas), true),
                    criarCelula(fmtInt.format(item.setores), true),
                ]);
            }
        }

        const tbodyFcuQuintil = document.getElementById("tbody-fcu-quintil");
        if (tbodyFcuQuintil) {
            for (const q of renda.fcu_por_quintil) {
                adicionarLinha(tbodyFcuQuintil, [
                    criarCelula(formatarQuintil(q.quintil)),
                    criarCelula(
                        `${calcPct(q.pessoas_acima_800_fcu, q.pessoas_base_fcu)} (${fmtInt.format(q.pessoas_base_fcu)} na base)`,
                        true
                    ),
                    criarCelula(
                        `${calcPct(q.pessoas_acima_800_demais, q.pessoas_base_demais)} (${fmtInt.format(q.pessoas_base_demais)} na base)`,
                        true
                    ),
                ]);
            }
        }

        const tbodyLeituras = document.getElementById("tbody-leituras-equip");
        if (tbodyLeituras) {
            const l = equipamentos.leituras;
            const prefixoDois = l.dois_ou_mais_tipos ? `${fmtInt.format(convencoes.limiares_m.length)} ou mais` : "";
            const linhasLeituras = [
                ["Todos os espaços mapeados", l.todos_os_espacos],
                [
                    `Ao menos ${fmtInt.format(l.ao_menos_1_tipo ? 1 : 0)} tipo de equipamento mapeado`,
                    l.ao_menos_1_tipo,
                ],
                [`${prefixoDois} tipos de equipamento mapeado`, l.dois_ou_mais_tipos],
            ];
            for (const [rotulo, item] of linhasLeituras) {
                adicionarLinha(tbodyLeituras, [
                    criarCelula(rotulo),
                    criarCelula(
                        `${calcPct(item.pessoas_acima_400, base.pessoas)} (${fmtInt.format(item.pessoas_acima_400)})`,
                        true
                    ),
                    criarCelula(
                        `${calcPct(item.pessoas_acima_800, base.pessoas)} (${fmtInt.format(item.pessoas_acima_800)})`,
                        true
                    ),
                ]);
            }
        }

        const tbodyFunil = document.getElementById("tbody-funil-equip");
        if (tbodyFunil) {
            const f = equipamentos.funil;
            const linhasFunil = [
                ["Parque infantil", f.infantil],
                ["Quadra, campo ou equipamento de ginástica", f.esporte],
                ["Banco", f.permanencia],
                ["Iluminação", f.iluminacao],
            ];
            for (const [rotulo, item] of linhasFunil) {
                adicionarLinha(tbodyFunil, [
                    criarCelula(rotulo),
                    criarCelula(fmtInt.format(item.baixados), true),
                    criarCelula(fmtInt.format(item.associados), true),
                    criarCelula(fmtInt.format(item.pares), true),
                ]);
            }
        }
    }

    function montarFiguras(figuras) {
        for (const item of figuras) {
            const match = item.arquivo.match(/^(\d+\.\d+)-/);
            if (!match) {
                continue;
            }
            const secao = SECAO_POR_PREFIXO[match[1]];
            if (!secao) {
                continue;
            }
            const galeria = document.querySelector(`.galeria-figuras[data-secao="${secao}"]`);
            if (!galeria) {
                continue;
            }

            const figure = document.createElement("figure");
            figure.className = "figura-estudo";

            const titulo = document.createElement("p");
            titulo.className = "figura-titulo";
            titulo.textContent = item.titulo;

            const img = document.createElement("img");
            img.src = `figures/${item.arquivo}`;
            img.alt = item.alt;
            img.loading = "lazy";

            const legenda = document.createElement("figcaption");
            legenda.textContent = item.legenda;

            figure.appendChild(titulo);
            figure.appendChild(img);
            figure.appendChild(legenda);
            galeria.appendChild(figure);
        }
    }

    function mostrarErroDados() {
        const aviso = document.getElementById("erro-dados");
        if (aviso) {
            aviso.textContent = "Não foi possível carregar os dados.";
            aviso.hidden = false;
        }
    }

    async function iniciar() {
        try {
            const [respResumo, respFiguras] = await Promise.all([
                fetch("data/resumo_indicadores.json"),
                fetch("data/figuras.json"),
            ]);
            if (!respResumo.ok || !respFiguras.ok) {
                mostrarErroDados();
                return;
            }
            const [resumo, figuras] = await Promise.all([
                respResumo.json(),
                respFiguras.json(),
            ]);
            preencherMarcadores(construirMapaValores(resumo));
            preencherTabelas(resumo);
            montarFiguras(figuras);
        } catch (_erro) {
            mostrarErroDados();
        }
    }

    document.addEventListener("DOMContentLoaded", iniciar);
})();
