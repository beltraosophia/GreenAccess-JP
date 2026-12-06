(function () {
    "use strict";

    const URL_BAIRROS = "data/bairros.json";
    const URL_RESUMO = "data/resumo_indicadores.json";
    const ID_CONTEINER = "ranking";
    const LOCALIDADE = "pt-BR";
    const ESPACO_INSEPARAVEL = "\u00a0";

    const CASAS_PERCENTUAL = 1;
    const BASE_DECIMAL = 10;
    const ESCALA_PERCENTUAL = 100;
    const MEIA_UNIDADE = 0.5;
    const ORDEM_CRESCENTE = 1;
    const ORDEM_DECRESCENTE = -1;
    const ZERO = 0;
    const ESCALA_MAXIMA = 1;

    const TRAVESSAO_AUSENTE = "—";
    const DIRECAO_CRESCENTE = "ascending";
    const DIRECAO_DECRESCENTE = "descending";
    const DIRECAO_NENHUMA = "none";
    const ORDENACAO_PADRAO = {
        coluna: "pessoasAcima",
        direcao: DIRECAO_DECRESCENTE
    };

    const FMT_INT = new Intl.NumberFormat(LOCALIDADE, {
        maximumFractionDigits: ZERO
    });

    const FMT_PCT = new Intl.NumberFormat(LOCALIDADE, {
        minimumFractionDigits: CASAS_PERCENTUAL,
        maximumFractionDigits: CASAS_PERCENTUAL
    });

    function normalizarTexto(texto) {
        return String(texto || "")
            .normalize("NFD")
            .replace(/[\u0300-\u036f]/g, "")
            .toLowerCase();
    }

    function calcularPercentual(pessoasAcima, pessoasBase) {
        if (!Number.isFinite(pessoasBase) || pessoasBase <= ZERO) {
            return null;
        }
        return (pessoasAcima / pessoasBase) * ESCALA_PERCENTUAL;
    }

    function calcularEscalaBarra(valor, maximoGlobal) {
        if (!Number.isFinite(maximoGlobal) || maximoGlobal <= ZERO) {
            return ZERO;
        }
        if (!Number.isFinite(valor) || valor <= ZERO) {
            return ZERO;
        }
        const escala = valor / maximoGlobal;
        return escala > ESCALA_MAXIMA ? ESCALA_MAXIMA : escala;
    }

    function filtrarBairros(lista, consulta) {
        const termo = normalizarTexto(consulta).trim();
        if (!termo) {
            return lista.slice();
        }
        return lista.filter(function (item) {
            return normalizarTexto(item.nome).includes(termo);
        });
    }

    function proximaOrdenacao(estadoAtual, colunaClicada) {
        if (estadoAtual.coluna === colunaClicada) {
            return {
                coluna: colunaClicada,
                direcao: estadoAtual.direcao === DIRECAO_CRESCENTE
                    ? DIRECAO_DECRESCENTE
                    : DIRECAO_CRESCENTE
            };
        }
        return {
            coluna: colunaClicada,
            direcao: colunaClicada === "nome" ? DIRECAO_CRESCENTE : DIRECAO_DECRESCENTE
        };
    }

    function compararNomes(a, b) {
        return a.nome.localeCompare(b.nome, LOCALIDADE);
    }

    function ordenarBairros(lista, coluna, direcao) {
        const fator = direcao === DIRECAO_CRESCENTE ? ORDEM_CRESCENTE : ORDEM_DECRESCENTE;
        return lista.slice().sort(function (a, b) {
            if (coluna === "nome") {
                return compararNomes(a, b) * fator;
            }
            if (coluna === "percentual") {
                // Bairros sem população base ficam sempre por último, em qualquer direção.
                if (a.percentual === null && b.percentual === null) {
                    return compararNomes(a, b);
                }
                if (a.percentual === null) {
                    return ORDEM_CRESCENTE;
                }
                if (b.percentual === null) {
                    return ORDEM_DECRESCENTE;
                }
            }
            const diferenca = (a[coluna] - b[coluna]) * fator;
            return diferenca !== ZERO ? diferenca : compararNomes(a, b);
        });
    }

    function obterMaiorLimiar(resumo) {
        const limiares = resumo && resumo.convencoes && resumo.convencoes.limiares_m;
        if (!Array.isArray(limiares)) {
            throw new Error("Lista de limiares ausente no resumo.");
        }
        const validos = limiares.filter(function (valor) {
            return typeof valor === "number" && Number.isFinite(valor) && valor > ZERO;
        });
        if (validos.length === ZERO) {
            throw new Error("Nenhum limiar válido encontrado no resumo.");
        }
        return Math.max.apply(null, validos);
    }

    function prepararBairros(brutos, limiar) {
        if (!Array.isArray(brutos) || brutos.length === ZERO) {
            throw new Error("Dados de bairros vazios ou inválidos.");
        }
        const chavePessoas = "pessoas_acima_" + limiar;
        const chavePct = "pct_acima_" + limiar;
        const tolerancia = MEIA_UNIDADE * Math.pow(BASE_DECIMAL, -CASAS_PERCENTUAL);

        let maximoPessoasAcima = ZERO;
        const bairros = brutos.map(function (item) {
            if (
                !item ||
                typeof item.bairro !== "string" ||
                !Object.prototype.hasOwnProperty.call(item, chavePessoas) ||
                typeof item[chavePessoas] !== "number" ||
                !Number.isFinite(item[chavePessoas]) ||
                typeof item.pessoas_base !== "number" ||
                !Number.isFinite(item.pessoas_base)
            ) {
                throw new Error("Chave esperada ausente nos dados de bairros: " + chavePessoas);
            }

            const pessoasAcima = item[chavePessoas];
            const pessoasBase = item.pessoas_base;
            const percentual = calcularPercentual(pessoasAcima, pessoasBase);

            if (
                percentual !== null &&
                Object.prototype.hasOwnProperty.call(item, chavePct) &&
                typeof item[chavePct] === "number" &&
                Number.isFinite(item[chavePct]) &&
                Math.abs(percentual - item[chavePct]) > tolerancia
            ) {
                console.error(
                    "Divergência no percentual de " + item.bairro +
                    ": calculado=" + percentual + ", JSON=" + item[chavePct]
                );
            }

            if (pessoasAcima > maximoPessoasAcima) {
                maximoPessoasAcima = pessoasAcima;
            }

            return {
                nome: item.bairro,
                pessoasAcima: pessoasAcima,
                percentual: percentual,
                pessoasBase: pessoasBase
            };
        });

        return {
            bairros: bairros,
            maximoPessoasAcima: maximoPessoasAcima
        };
    }

    function formatarPercentual(percentual) {
        if (percentual === null) {
            return TRAVESSAO_AUSENTE;
        }
        const textoFormatado = FMT_PCT.format(percentual) + "%";
        if (percentual > ZERO && textoFormatado === FMT_PCT.format(ZERO) + "%") {
            const menorExibivel = Math.pow(BASE_DECIMAL, -CASAS_PERCENTUAL);
            return "menos de " + FMT_PCT.format(menorExibivel) + "%";
        }
        return textoFormatado;
    }

    function criarLinhaBairro(item, maximoPessoasAcima) {
        const tr = document.createElement("tr");

        const tdNome = document.createElement("td");
        tdNome.className = "ranking-celula-nome";
        tdNome.textContent = item.nome;

        const tdPessoas = document.createElement("td");
        tdPessoas.className = "ranking-celula-num";
        const envoltorioBarra = document.createElement("div");
        envoltorioBarra.className = "ranking-celula-barra";

        const trilha = document.createElement("span");
        trilha.className = "ranking-barra-trilha";
        trilha.setAttribute("aria-hidden", "true");

        const preenchimento = document.createElement("span");
        preenchimento.className = "ranking-barra-preenchimento";
        const escala = calcularEscalaBarra(item.pessoasAcima, maximoPessoasAcima);
        preenchimento.style.width = (escala * ESCALA_PERCENTUAL) + "%";
        trilha.append(preenchimento);

        const numero = document.createElement("span");
        numero.className = "ranking-numero";
        numero.textContent = FMT_INT.format(item.pessoasAcima);

        envoltorioBarra.append(trilha, numero);
        tdPessoas.append(envoltorioBarra);

        const tdPercentual = document.createElement("td");
        tdPercentual.className = "ranking-celula-num";
        tdPercentual.textContent = formatarPercentual(item.percentual);

        const tdBase = document.createElement("td");
        tdBase.className = "ranking-celula-num";
        tdBase.textContent = FMT_INT.format(item.pessoasBase);

        tr.append(tdNome, tdPessoas, tdPercentual, tdBase);
        return tr;
    }

    function construirInterface(conteiner, dadosPreparados, limiar) {
        const todos = dadosPreparados.bairros;
        const maximoPessoasAcima = dadosPreparados.maximoPessoasAcima;
        const limiarTexto = FMT_INT.format(limiar) + ESPACO_INSEPARAVEL + "m";

        const colunas = [
            { id: "nome", rotulo: "Bairro", classe: "ranking-col-nome" },
            { id: "pessoasAcima", rotulo: "Pessoas acima de " + limiarTexto, classe: "ranking-col-barra" },
            { id: "percentual", rotulo: "Percentual do bairro", classe: "ranking-col-num" },
            { id: "pessoasBase", rotulo: "População do bairro", classe: "ranking-col-num" }
        ];

        const estado = {
            consulta: "",
            ordenacao: {
                coluna: ORDENACAO_PADRAO.coluna,
                direcao: ORDENACAO_PADRAO.direcao
            }
        };

        const controles = document.createElement("div");
        controles.className = "ranking-controles";

        const grupoBusca = document.createElement("div");
        grupoBusca.className = "ranking-busca-grupo";

        const rotuloBusca = document.createElement("label");
        rotuloBusca.className = "ranking-busca-rotulo";
        rotuloBusca.setAttribute("for", "ranking-busca");
        rotuloBusca.textContent = "Buscar bairro";

        const campoBusca = document.createElement("input");
        campoBusca.id = "ranking-busca";
        campoBusca.type = "search";
        campoBusca.className = "ranking-busca-campo";
        campoBusca.autocomplete = "off";

        grupoBusca.append(rotuloBusca, campoBusca);

        const contador = document.createElement("p");
        contador.className = "ranking-contador";
        contador.setAttribute("aria-live", "polite");

        controles.append(grupoBusca, contador);

        const wrapper = document.createElement("div");
        wrapper.className = "ranking-tabela-wrap";

        const tabela = document.createElement("table");
        tabela.className = "ranking-tabela";

        const legenda = document.createElement("caption");
        legenda.className = "ranking-legenda";
        legenda.textContent =
            "Pessoas que vivem em setores a mais de " + limiarTexto +
            ", em linha reta, da praça ou parque mapeado no OpenStreetMap mais próximo, por bairro.";

        const thead = document.createElement("thead");
        const linhaCabecalho = document.createElement("tr");
        const cabecalhosPorColuna = {};

        colunas.forEach(function (coluna) {
            const th = document.createElement("th");
            th.scope = "col";
            th.className = coluna.classe;
            th.setAttribute(
                "aria-sort",
                coluna.id === estado.ordenacao.coluna ? estado.ordenacao.direcao : DIRECAO_NENHUMA
            );

            const botao = document.createElement("button");
            botao.type = "button";
            botao.className = "ranking-ordenar";
            botao.textContent = coluna.rotulo;

            botao.addEventListener("click", function () {
                estado.ordenacao = proximaOrdenacao(estado.ordenacao, coluna.id);
                atualizarCabecalhos();
                renderizarCorpo();
            });

            th.append(botao);
            linhaCabecalho.append(th);
            cabecalhosPorColuna[coluna.id] = th;
        });

        thead.append(linhaCabecalho);

        const tbody = document.createElement("tbody");
        tabela.append(legenda, thead, tbody);
        wrapper.append(tabela);

        const nota = document.createElement("p");
        nota.className = "ranking-nota";
        nota.textContent =
            "O percentual vem sempre com a população do bairro: em bairros com poucos moradores, " +
            "poucas pessoas mudam muito o percentual. Nenhum bairro foi omitido.";

        function atualizarCabecalhos() {
            colunas.forEach(function (coluna) {
                const direcao = coluna.id === estado.ordenacao.coluna
                    ? estado.ordenacao.direcao
                    : DIRECAO_NENHUMA;
                cabecalhosPorColuna[coluna.id].setAttribute("aria-sort", direcao);
            });
        }

        function renderizarCorpo() {
            const filtrados = filtrarBairros(todos, estado.consulta);
            const ordenados = ordenarBairros(
                filtrados,
                estado.ordenacao.coluna,
                estado.ordenacao.direcao
            );

            contador.textContent =
                FMT_INT.format(ordenados.length) +
                " de " +
                FMT_INT.format(todos.length) +
                " bairros";

            const fragmento = document.createDocumentFragment();
            if (ordenados.length === ZERO) {
                const trVazio = document.createElement("tr");
                const tdVazio = document.createElement("td");
                tdVazio.className = "ranking-vazio";
                tdVazio.colSpan = colunas.length;
                tdVazio.textContent = "Nenhum bairro encontrado.";
                trVazio.append(tdVazio);
                fragmento.append(trVazio);
            } else {
                ordenados.forEach(function (item) {
                    fragmento.append(criarLinhaBairro(item, maximoPessoasAcima));
                });
            }

            tbody.textContent = "";
            tbody.append(fragmento);
        }

        campoBusca.addEventListener("input", function () {
            estado.consulta = campoBusca.value;
            renderizarCorpo();
        });

        conteiner.textContent = "";
        conteiner.append(controles, wrapper, nota);
        const totalZeros = todos.filter(function (item) {
            return item.pessoasAcima === ZERO;
        }).length;
        if (totalZeros > ZERO) {
            const notaZeros = document.createElement("p");
            notaZeros.className = "ranking-nota";
            notaZeros.textContent =
                "Bairros com zero pessoas acima de " + limiarTexto +
                " (" + FMT_INT.format(totalZeros) + " no total): nenhum setor com moradores " +
                "desses bairros tem o ponto representativo a mais de " + limiarTexto +
                " de uma praça ou parque mapeado no OpenStreetMap; por isso eles ficam no fim da ordem padrão.";
            conteiner.append(notaZeros);
        }
        renderizarCorpo();
    }

    function mostrarErro(conteiner, mensagem) {
        const aviso = document.createElement("p");
        aviso.className = "ranking-erro";
        aviso.textContent = mensagem;
        conteiner.textContent = "";
        conteiner.append(aviso);
    }

    async function carregarJson(caminho) {
        const resposta = await fetch(caminho);
        if (!resposta.ok) {
            throw new Error("Falha ao carregar " + caminho + " (HTTP " + resposta.status + ")");
        }
        return resposta.json();
    }

    async function iniciarRanking() {
        const conteiner = document.getElementById(ID_CONTEINER);
        if (!conteiner) {
            return;
        }
        try {
            const resultados = await Promise.all([
                carregarJson(URL_BAIRROS),
                carregarJson(URL_RESUMO)
            ]);
            const limiar = obterMaiorLimiar(resultados[1]);
            const dadosPreparados = prepararBairros(resultados[0], limiar);
            construirInterface(conteiner, dadosPreparados, limiar);
        } catch (erro) {
            console.error("Erro ao iniciar o ranking de bairros:", erro);
            mostrarErro(conteiner, "Não foi possível carregar os dados do ranking de bairros.");
        }
    }

    if (typeof document !== "undefined") {
        if (document.readyState === "loading") {
            document.addEventListener("DOMContentLoaded", iniciarRanking);
        } else {
            iniciarRanking();
        }
    }

    // permite teste em Node
    if (typeof module !== "undefined") {
        module.exports = {
            CASAS_PERCENTUAL: CASAS_PERCENTUAL,
            ORDENACAO_PADRAO: ORDENACAO_PADRAO,
            normalizarTexto: normalizarTexto,
            calcularPercentual: calcularPercentual,
            calcularEscalaBarra: calcularEscalaBarra,
            filtrarBairros: filtrarBairros,
            proximaOrdenacao: proximaOrdenacao,
            ordenarBairros: ordenarBairros,
            obterMaiorLimiar: obterMaiorLimiar,
            prepararBairros: prepararBairros,
            formatarPercentual: formatarPercentual
        };
    }
}());
