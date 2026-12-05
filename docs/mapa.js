import * as maplibregl from "./vendor/maplibre-gl.mjs";

// Diâmetro do maior círculo como fração da largura do contêiner no zoom inicial.
const PROPORCAO_DIAMETRO_MAX = 0.03;

const ESTILO_VERSAO = 8;
const LARGURA_CONTORNO_CIRCULO = 0.5;
const LARGURA_LINHA_LIMITE = 1;
const LARGURA_LINHA_FCU = 1;
const LARGURA_HALO_FCU = 2;
const LARGURA_CONTORNO_ESPACO = 1;
const MARGEM_ENQUADRAMENTO = 20;
// Fator de multiplicação do raio dos círculos a cada nível de zoom.
const FATOR_CRESCIMENTO_ZOOM = 1.5;
const ZOOM_MIN_INTERP = 0;
const ZOOM_MAX_INTERP = 22;
const PASSOS_ESCALA = [1, 2, 5];
const TOTAL_CIRCULOS_CHAVE = 4;
const BASE_DECIMAL = 10;
const CASAS_DISTANCIA = 1;
const CASAS_PERCENTUAL = 1;
const OPACIDADE_TOTAL = 1;
const MIN_TIPOS_UM = 1;
const MIN_TIPOS_DOIS = 2;
const QUINTIL_MIN = 1;
const QUINTIL_MAX = 5;
const CEM_POR_CENTO = 100;
const MARGEM_SVG = 2;
const LARGURA_BORDA_SVG = 1;
const SVG_NS = "http://www.w3.org/2000/svg";
const ESPACO_INSEPARAVEL = "\u00a0";

const COR_FUNDO = "#FFFFFF";
const COR_LIMITE = "#707070";
const COR_ESPACO_ATIVO = "#1B5E3A";
const COR_ESPACO_INATIVO = "#E6F2EA";
const COR_FCU = "#333333";
const COR_HALO_FCU = "#FFFFFF";
const COR_CONTORNO_CIRCULO = "#FFFFFF";
const COR_FAIXA_CURTA = "#F3D9C9";
const COR_FAIXA_MEDIA = "#D98F6B";
const COR_FAIXA_LONGA = "#8C2D19";
const COR_RENDA_BAIXA_LONGE = "#8C2D19";
const COR_RENDA_BAIXA_PERTO = "#F3D9C9";
const COR_RENDA_ALTA_LONGE = "#2B5C8F";
const COR_RENDA_ALTA_PERTO = "#BFD3E6";
const COR_SEM_RENDA = "#BDBDBD";
const COR_CHAVE_PREENCHIMENTO = "#D9D9D9";
const COR_CHAVE_CONTORNO = "#707070";

const FMT_INT = new Intl.NumberFormat("pt-BR", {
    maximumFractionDigits: 0
});

const FMT_DIST = new Intl.NumberFormat("pt-BR", {
    minimumFractionDigits: CASAS_DISTANCIA,
    maximumFractionDigits: CASAS_DISTANCIA
});

const FMT_PCT = new Intl.NumberFormat("pt-BR", {
    minimumFractionDigits: CASAS_PERCENTUAL,
    maximumFractionDigits: CASAS_PERCENTUAL
});

// Carrega JSON ou GeoJSON relativo à página e falha se a resposta HTTP não for válida.
async function carregarJson(caminho) {
    const resposta = await fetch(caminho);
    if (!resposta.ok) {
        throw new Error("Falha ao carregar " + caminho);
    }
    return resposta.json();
}

// Exibe mensagem curta dentro do contêiner quando algum dado não puder ser carregado.
function mostrarErroMapa(mapaEl) {
    mapaEl.replaceChildren();
    const aviso = document.createElement("p");
    aviso.className = "mapa-erro";
    aviso.textContent = "Não foi possível carregar os dados do mapa.";
    mapaEl.appendChild(aviso);
}

// Percorre recursivamente uma árvore de coordenadas GeoJSON para expandir a caixa envolvente.
function expandirCaixa(coords, caixa) {
    if (!Array.isArray(coords) || coords.length === 0) {
        return;
    }
    if (typeof coords[0] === "number" && typeof coords[1] === "number") {
        if (coords[0] < caixa.minLng) {
            caixa.minLng = coords[0];
        }
        if (coords[0] > caixa.maxLng) {
            caixa.maxLng = coords[0];
        }
        if (coords[1] < caixa.minLat) {
            caixa.minLat = coords[1];
        }
        if (coords[1] > caixa.maxLat) {
            caixa.maxLat = coords[1];
        }
        return;
    }
    for (const item of coords) {
        expandirCaixa(item, caixa);
    }
}

// Calcula a caixa envolvente do limite municipal sem coordenadas fixas no código.
function calcularCaixaLimite(geojson) {
    const caixa = {
        minLng: Infinity,
        minLat: Infinity,
        maxLng: -Infinity,
        maxLat: -Infinity
    };
    const feicoes = geojson && Array.isArray(geojson.features) ? geojson.features : [];
    for (const feicao of feicoes) {
        if (feicao && feicao.geometry) {
            expandirCaixa(feicao.geometry.coordinates, caixa);
        }
    }
    return [
        [caixa.minLng, caixa.minLat],
        [caixa.maxLng, caixa.maxLat]
    ];
}

// Obtém o maior valor populacional entre os setores para calibrar a área dos círculos.
function obterMaxPessoas(setoresGeojson) {
    let maximo = 0;
    const feicoes = setoresGeojson && Array.isArray(setoresGeojson.features) ? setoresGeojson.features : [];
    for (const feicao of feicoes) {
        const valor = feicao && feicao.properties ? Number(feicao.properties.pessoas) : 0;
        if (Number.isFinite(valor) && valor > maximo) {
            maximo = valor;
        }
    }
    return maximo;
}

// Gera os quatro valores de referência da sequência 1-2-5 que não ultrapassam o máximo observado.
function calcularValoresChave(maxPessoas) {
    const serie = [];
    let potencia = 1;
    while (potencia <= maxPessoas) {
        for (const fator of PASSOS_ESCALA) {
            const candidato = fator * potencia;
            if (candidato <= maxPessoas) {
                serie.push(candidato);
            }
        }
        potencia *= BASE_DECIMAL;
    }
    if (serie.length <= TOTAL_CIRCULOS_CHAVE) {
        return serie;
    }
    return serie.slice(serie.length - TOTAL_CIRCULOS_CHAVE);
}

// Deriva chaves e rótulos de texto a partir dos limiares definidos em resumo_indicadores.json.
function construirConvencoes(resumo) {
    const limiares = resumo.convencoes.limiares_m;
    const limiarCurto = limiares[0];
    const limiarLongo = limiares[1];
    return {
        limiarCurto,
        limiarLongo,
        chaveAteCurto: "ate_" + limiarCurto,
        chaveMedia: limiarCurto + "_" + limiarLongo,
        chaveAcimaLongo: "acima_" + limiarLongo,
        chaveRendaBaixaLonge: "abaixo_mediana_acima_" + limiarLongo,
        chaveRendaBaixaPerto: "abaixo_mediana_ate_" + limiarLongo,
        chaveRendaAltaLonge: "mediana_ou_acima_acima_" + limiarLongo,
        chaveRendaAltaPerto: "mediana_ou_acima_ate_" + limiarLongo,
        chavePessoasAcimaLongo: "pessoas_acima_" + limiarLongo,
        rotuloCurto: "até " + FMT_INT.format(limiarCurto) + ESPACO_INSEPARAVEL + "m",
        rotuloMedio: FMT_INT.format(limiarCurto) + " a " + FMT_INT.format(limiarLongo) + ESPACO_INSEPARAVEL + "m",
        rotuloLongo: "acima de " + FMT_INT.format(limiarLongo) + ESPACO_INSEPARAVEL + "m",
        rotuloAteLongo: "até " + FMT_INT.format(limiarLongo) + ESPACO_INSEPARAVEL + "m"
    };
}

// Constrói a expressão de cor dos círculos por faixa de distância na rampa terracota.
function expressaoCorFaixa(nomeCampo, conv) {
    return [
        "match",
        ["get", nomeCampo],
        conv.chaveAteCurto, COR_FAIXA_CURTA,
        conv.chaveMedia, COR_FAIXA_MEDIA,
        conv.chaveAcimaLongo, COR_FAIXA_LONGA,
        COR_SEM_RENDA
    ];
}

// Constrói a expressão de cor dos círculos para o cruzamento de renda e proximidade.
function expressaoCorRenda(conv) {
    return [
        "match",
        ["coalesce", ["get", "classe_renda"], ""],
        conv.chaveRendaBaixaLonge, COR_RENDA_BAIXA_LONGE,
        conv.chaveRendaBaixaPerto, COR_RENDA_BAIXA_PERTO,
        conv.chaveRendaAltaLonge, COR_RENDA_ALTA_LONGE,
        conv.chaveRendaAltaPerto, COR_RENDA_ALTA_PERTO,
        COR_SEM_RENDA
    ];
}

// Constrói a expressão de cor dos espaços conforme o mínimo de tipos exigido na visão.
function expressaoCorEspacos(minTipos) {
    if (!minTipos) {
        return COR_ESPACO_ATIVO;
    }
    return [
        "case",
        [">=", ["coalesce", ["get", "tipos"], 0], minTipos],
        COR_ESPACO_ATIVO,
        COR_ESPACO_INATIVO
    ];
}

// Constrói a expressão de raio proporcional à raiz quadrada da população e escalada por zoom.
function expressaoRaioCirculo(maxPessoas, raioMaxInicial, zoomInicial) {
    const fatorMin = raioMaxInicial * Math.pow(FATOR_CRESCIMENTO_ZOOM, ZOOM_MIN_INTERP - zoomInicial);
    const fatorMax = raioMaxInicial * Math.pow(FATOR_CRESCIMENTO_ZOOM, ZOOM_MAX_INTERP - zoomInicial);
    const raizRelativa = ["sqrt", ["/", ["coalesce", ["get", "pessoas"], 0], maxPessoas]];
    return [
        "interpolate",
        ["exponential", FATOR_CRESCIMENTO_ZOOM],
        ["zoom"],
        ZOOM_MIN_INTERP, ["*", raizRelativa, fatorMin],
        ZOOM_MAX_INTERP, ["*", raizRelativa, fatorMax]
    ];
}

// Monta o objeto de estilo MapLibre v8 sem fontes externas nem camadas de rótulo.
function criarEstiloMapa(dados, conv) {
    return {
        version: ESTILO_VERSAO,
        sources: {
            "limite-municipal": {
                type: "geojson",
                data: dados.limite
            },
            "espacos": {
                type: "geojson",
                data: dados.espacos
            },
            "contorno-fcu": {
                type: "geojson",
                data: dados.contornoFcu
            },
            "pontos-setores": {
                type: "geojson",
                data: dados.setores
            }
        },
        layers: [
            {
                id: "fundo",
                type: "background",
                paint: {
                    "background-color": COR_FUNDO
                }
            },
            {
                id: "limite-municipal",
                type: "line",
                source: "limite-municipal",
                paint: {
                    "line-color": COR_LIMITE,
                    "line-width": LARGURA_LINHA_LIMITE
                }
            },
            {
                id: "espacos",
                type: "fill",
                source: "espacos",
                paint: {
                    "fill-color": COR_ESPACO_ATIVO
                }
            },
            {
                id: "espacos-contorno",
                type: "line",
                source: "espacos",
                layout: {
                    visibility: "none"
                },
                paint: {
                    "line-color": COR_ESPACO_ATIVO,
                    "line-width": LARGURA_CONTORNO_ESPACO
                }
            },
            {
                id: "setores-circulos",
                type: "circle",
                source: "pontos-setores",
                layout: {
                    // Ordena do maior para o menor para manter círculos menores visíveis acima dos maiores.
                    "circle-sort-key": ["-", ["coalesce", ["get", "pessoas"], 0]]
                },
                paint: {
                    "circle-opacity": OPACIDADE_TOTAL,
                    "circle-stroke-color": COR_CONTORNO_CIRCULO,
                    "circle-stroke-width": LARGURA_CONTORNO_CIRCULO,
                    "circle-stroke-opacity": OPACIDADE_TOTAL,
                    "circle-color": expressaoCorFaixa("faixa", conv),
                    "circle-radius": 0
                }
            },
            {
                id: "contorno-fcu-halo",
                type: "line",
                source: "contorno-fcu",
                layout: {
                    visibility: "none"
                },
                paint: {
                    "line-color": COR_HALO_FCU,
                    "line-width": LARGURA_HALO_FCU
                }
            },
            {
                id: "contorno-fcu",
                type: "line",
                source: "contorno-fcu",
                layout: {
                    visibility: "none"
                },
                paint: {
                    "line-color": COR_FCU,
                    "line-width": LARGURA_LINHA_FCU
                }
            }
        ]
    };
}

// Cria um grupo de botões de rádio acessível por teclado e retorna o fieldset.
function criarGrupoRadios(classe, nomeGrupo, tituloGrupo, opcoes, valorInicial, aoMudar) {
    const fieldset = document.createElement("fieldset");
    fieldset.className = classe;

    const legend = document.createElement("legend");
    legend.className = "sr-only";
    legend.textContent = tituloGrupo;
    fieldset.appendChild(legend);

    const container = document.createElement("div");
    container.className = "mapa-opcoes";
    for (const opcao of opcoes) {
        const label = document.createElement("label");
        label.className = "mapa-opcao";

        const input = document.createElement("input");
        input.type = "radio";
        input.name = nomeGrupo;
        input.value = opcao.valor;
        input.checked = opcao.valor === valorInicial;
        input.addEventListener("change", () => {
            if (input.checked) {
                aoMudar(opcao.valor);
            }
        });

        const texto = document.createElement("span");
        texto.textContent = opcao.rotulo;

        label.appendChild(input);
        label.appendChild(texto);
        container.appendChild(label);
    }
    fieldset.appendChild(container);
    return fieldset;
}

// Formata um percentual sobre a base populacional usando uma casa decimal no padrão pt-BR.
function formatarPercentual(parte, total) {
    if (!total) {
        return FMT_PCT.format(0) + "%";
    }
    return FMT_PCT.format((parte / total) * CEM_POR_CENTO) + "%";
}

// Atualiza o texto da linha-resumo acima do mapa conforme a visão e sub-opção ativas.
function atualizarLinhaResumo(resumoEl, resumoDados, conv, estado) {
    const base = resumoDados.base;
    const totalPessoas = base.pessoas;
    const totalSetores = base.setores_com_moradores;
    const limiarTexto = FMT_INT.format(conv.limiarLongo) + ESPACO_INSEPARAVEL + "m";

    if (estado.visao === "faixas") {
        const pessoasAcima = resumoDados.acima[String(conv.limiarLongo)].pessoas;
        const pct = formatarPercentual(pessoasAcima, totalPessoas);
        resumoEl.textContent = pct + " das " + FMT_INT.format(totalPessoas) + " pessoas (em "
            + FMT_INT.format(totalSetores) + " setores) estão acima de " + limiarTexto
            + " de uma praça ou parque mapeado no OpenStreetMap.";
        return;
    }

    if (estado.visao === "renda") {
        const cob = resumoDados.renda.cobertura;
        resumoEl.textContent = "Base de renda: " + FMT_INT.format(cob.base_renda.pessoas)
            + " pessoas (em " + FMT_INT.format(cob.base_renda.setores) + " setores); "
            + FMT_INT.format(cob.sigilo_renda.setores) + " setores sob sigilo de renda ("
            + FMT_INT.format(cob.sigilo_renda.pessoas) + " pessoas) e "
            + FMT_INT.format(cob.sem_moradores.setores)
            + " setores sem moradores ficam como \"sem dado de renda\".";
        return;
    }

    const leituras = resumoDados.equipamentos.leituras;
    const chaveLeitura = estado.leituraEquip === "dois" ? "dois_ou_mais_tipos" : "ao_menos_1_tipo";
    const rotuloLeitura = estado.leituraEquip === "dois"
        ? "Com dois ou mais tipos de equipamentos mapeados: "
        : "Com ao menos um tipo de equipamento mapeado: ";
    const pessoasLeitura = leituras[chaveLeitura][conv.chavePessoasAcimaLongo];
    const pessoasTodos = leituras.todos_os_espacos[conv.chavePessoasAcimaLongo];

    resumoEl.textContent = rotuloLeitura + formatarPercentual(pessoasLeitura, totalPessoas)
        + " (" + FMT_INT.format(pessoasLeitura) + " pessoas) das "
        + FMT_INT.format(totalPessoas) + " pessoas (em " + FMT_INT.format(totalSetores)
        + " setores) estão acima de " + limiarTexto
        + " de uma praça ou parque mapeado no OpenStreetMap; considerando todos os espaços: "
        + formatarPercentual(pessoasTodos, totalPessoas)
        + " (" + FMT_INT.format(pessoasTodos) + " pessoas).";
}

// Cria a barra contígua de caixas coloridas com os rótulos abaixo de cada caixa.
function criarFaixaLegenda(itens) {
    const faixa = document.createElement("div");
    faixa.className = "mapa-faixas-cores";
    for (const item of itens) {
        const coluna = document.createElement("div");
        coluna.className = "mapa-faixa-item";

        const caixa = document.createElement("span");
        caixa.className = "mapa-faixa-caixa";
        caixa.style.backgroundColor = item.cor;

        const rotulo = document.createElement("span");
        rotulo.className = "mapa-faixa-rotulo";
        rotulo.textContent = item.rotulo;

        coluna.appendChild(caixa);
        coluna.appendChild(rotulo);
        faixa.appendChild(coluna);
    }
    return faixa;
}

// Cria um item auxiliar da legenda representando preenchimento de polígono ou linha de contorno.
function criarItemAuxiliar(tipo, cor, texto, classeModificadora) {
    const item = document.createElement("span");
    item.className = "mapa-aux-item";

    const amostra = document.createElement("span");
    if (tipo === "linha") {
        amostra.className = "mapa-aux-linha";
        amostra.style.borderTopColor = cor;
    } else {
        amostra.className = classeModificadora
            ? "mapa-aux-amostra " + classeModificadora
            : "mapa-aux-amostra";
        amostra.style.backgroundColor = cor;
    }

    const rotulo = document.createElement("span");
    rotulo.textContent = texto;

    item.appendChild(amostra);
    item.appendChild(rotulo);
    return item;
}

// Renderiza a legenda de cores e feições em HTML conforme a visão selecionada.
function atualizarLegendaCores(blocoCoresEl, conv, estado) {
    blocoCoresEl.replaceChildren();

    const titulo = document.createElement("p");
    titulo.className = "mapa-legenda-titulo";

    if (estado.visao === "renda") {
        titulo.textContent = "Posição em relação à mediana de renda e ao limiar de "
            + FMT_INT.format(conv.limiarLongo) + ESPACO_INSEPARAVEL + "m";
        blocoCoresEl.appendChild(titulo);

        const itensRenda = [
            { cor: COR_RENDA_BAIXA_PERTO, rotulo: "abaixo da mediana, " + conv.rotuloAteLongo },
            { cor: COR_RENDA_BAIXA_LONGE, rotulo: "abaixo da mediana, " + conv.rotuloLongo },
            { cor: COR_RENDA_ALTA_PERTO, rotulo: "mediana ou acima, " + conv.rotuloAteLongo },
            { cor: COR_RENDA_ALTA_LONGE, rotulo: "mediana ou acima, " + conv.rotuloLongo },
            { cor: COR_SEM_RENDA, rotulo: "sem dado de renda" }
        ];
        blocoCoresEl.appendChild(criarFaixaLegenda(itensRenda));

        const nota = document.createElement("p");
        nota.className = "mapa-legenda-nota";
        nota.textContent = "O tom claro indica " + conv.rotuloAteLongo + ", o tom escuro indica "
            + conv.rotuloLongo + " e o contorno escuro marca Favelas e Comunidades Urbanas.";
        blocoCoresEl.appendChild(nota);

        const aux = document.createElement("div");
        aux.className = "mapa-legenda-aux";
        aux.appendChild(criarItemAuxiliar("caixa", COR_ESPACO_ATIVO, "Praças e parques mapeados no OpenStreetMap"));
        aux.appendChild(criarItemAuxiliar("linha", COR_FCU, "Favelas e Comunidades Urbanas"));
        blocoCoresEl.appendChild(aux);
        return;
    }

    titulo.textContent = estado.visao === "equipamentos"
        ? "Distância até o espaço com equipamento mapeado mais próximo"
        : "Distância até a praça ou parque mapeado no OpenStreetMap mais próximo";
    blocoCoresEl.appendChild(titulo);

    const itensFaixa = [
        { cor: COR_FAIXA_CURTA, rotulo: conv.rotuloCurto },
        { cor: COR_FAIXA_MEDIA, rotulo: conv.rotuloMedio },
        { cor: COR_FAIXA_LONGA, rotulo: conv.rotuloLongo }
    ];
    blocoCoresEl.appendChild(criarFaixaLegenda(itensFaixa));

    const aux = document.createElement("div");
    aux.className = "mapa-legenda-aux";
    if (estado.visao === "equipamentos") {
        const ehDois = estado.leituraEquip === "dois";
        const textoCom = ehDois
            ? "Espaço com dois ou mais tipos de equipamento mapeado"
            : "Espaço com equipamento mapeado";
        const textoSem = ehDois
            ? "Espaço com menos de dois tipos de equipamento mapeado"
            : "Espaço sem equipamento mapeado";
        aux.appendChild(criarItemAuxiliar("caixa", COR_ESPACO_ATIVO, textoCom));
        aux.appendChild(criarItemAuxiliar("caixa", COR_ESPACO_INATIVO, textoSem, "mapa-aux-amostra-contorno"));
    } else {
        aux.appendChild(criarItemAuxiliar("caixa", COR_ESPACO_ATIVO, "Praças e parques mapeados no OpenStreetMap"));
    }
    blocoCoresEl.appendChild(aux);
}

// Desenha os quatro círculos da chave de tamanho acompanhando exatamente o raio no zoom atual.
function atualizarChaveTamanho(blocoTamanhoEl, valoresChave, maxPessoas, raioMaxInicial, zoomInicial, zoomAtual) {
    blocoTamanhoEl.replaceChildren();

    const titulo = document.createElement("p");
    titulo.className = "mapa-legenda-titulo";
    titulo.textContent = "População residente no setor (área proporcional ao número de pessoas)";
    blocoTamanhoEl.appendChild(titulo);

    const linha = document.createElement("div");
    linha.className = "mapa-chave-tamanho";

    const escalaZoom = Math.pow(FATOR_CRESCIMENTO_ZOOM, zoomAtual - zoomInicial);
    for (const valor of valoresChave) {
        const raio = raioMaxInicial * Math.sqrt(valor / maxPessoas) * escalaZoom;
        const diametro = Math.max(2 * raio, 1);
        const tamanhoCaixa = Math.ceil(diametro + 2 * MARGEM_SVG);
        const centro = tamanhoCaixa / 2;

        const item = document.createElement("div");
        item.className = "mapa-chave-item";

        const svg = document.createElementNS(SVG_NS, "svg");
        svg.setAttribute("class", "mapa-chave-svg");
        svg.setAttribute("width", String(tamanhoCaixa));
        svg.setAttribute("height", String(tamanhoCaixa));
        svg.setAttribute("viewBox", "0 0 " + tamanhoCaixa + " " + tamanhoCaixa);
        svg.setAttribute("aria-hidden", "true");

        const circulo = document.createElementNS(SVG_NS, "circle");
        circulo.setAttribute("cx", String(centro));
        circulo.setAttribute("cy", String(centro));
        circulo.setAttribute("r", String(raio));
        circulo.setAttribute("fill", COR_CHAVE_PREENCHIMENTO);
        circulo.setAttribute("stroke", COR_CHAVE_CONTORNO);
        circulo.setAttribute("stroke-width", String(LARGURA_BORDA_SVG));

        svg.appendChild(circulo);

        const rotulo = document.createElement("span");
        rotulo.className = "mapa-chave-rotulo";
        rotulo.textContent = FMT_INT.format(valor);

        item.appendChild(svg);
        item.appendChild(rotulo);
        linha.appendChild(item);
    }

    blocoTamanhoEl.appendChild(linha);
}

// Traduz o código de faixa do GeoJSON para texto legível com os limiares do resumo.
function traduzirFaixa(codigo, conv) {
    if (codigo === conv.chaveAteCurto) {
        return conv.rotuloCurto;
    }
    if (codigo === conv.chaveMedia) {
        return conv.rotuloMedio;
    }
    if (codigo === conv.chaveAcimaLongo) {
        return conv.rotuloLongo;
    }
    return "sem informação";
}

// Cria uma linha de texto segura no conteúdo DOM do popup usando textContent.
function criarLinhaPopup(rotulo, valor) {
    const p = document.createElement("p");
    p.className = "mapa-popup-linha";
    p.textContent = rotulo + ": " + valor;
    return p;
}

// Monta o conteúdo DOM do popup para um setor censitário clicado.
function criarConteudoPopupSetor(props, conv, estado) {
    const caixa = document.createElement("div");
    caixa.className = "mapa-popup-lista";

    let campoFaixa = "faixa";
    let campoDistancia = "distancia_m";
    if (estado.visao === "equipamentos") {
        campoFaixa = estado.leituraEquip === "dois" ? "faixa_c" : "faixa_b";
        campoDistancia = estado.leituraEquip === "dois" ? "distancia_c_m" : "distancia_b_m";
    }

    const bairro = props.bairro ? String(props.bairro) : "sem informação";
    const pessoas = Number(props.pessoas);
    const distancia = Number(props[campoDistancia]);
    const quintil = props.quintil;
    const textoRenda = typeof quintil === "number" && quintil >= QUINTIL_MIN && quintil <= QUINTIL_MAX
        ? "quintil " + FMT_INT.format(quintil)
        : "sem dado de renda";

    caixa.appendChild(criarLinhaPopup("Bairro", bairro));
    caixa.appendChild(criarLinhaPopup("Pessoas", Number.isFinite(pessoas) ? FMT_INT.format(pessoas) : "sem informação"));
    caixa.appendChild(criarLinhaPopup("Faixa de distância", traduzirFaixa(props[campoFaixa], conv)));
    caixa.appendChild(criarLinhaPopup("Distância", Number.isFinite(distancia) ? FMT_DIST.format(distancia) + ESPACO_INSEPARAVEL + "m" : "sem informação"));
    caixa.appendChild(criarLinhaPopup("Favelas e Comunidades Urbanas", props.fcu === true ? "sim" : "não"));
    caixa.appendChild(criarLinhaPopup("Renda", textoRenda));
    return caixa;
}

// Monta o conteúdo DOM do popup para uma praça ou parque clicado.
function criarConteudoPopupEspaco(props) {
    const caixa = document.createElement("div");
    caixa.className = "mapa-popup-lista";

    const nome = props.nome ? String(props.nome) : "sem nome";
    const area = Number(props.area_m2);
    const areaTexto = Number.isFinite(area)
        ? (Number.isInteger(area) ? FMT_INT.format(area) : FMT_DIST.format(area)) + ESPACO_INSEPARAVEL + "m²"
        : "sem informação";
    const faixaArea = props.faixa_area ? String(props.faixa_area) : "sem informação";

    const tiposPresentes = [];
    if (props.infantil === true) {
        tiposPresentes.push("Parque infantil");
    }
    if (props.esporte === true) {
        tiposPresentes.push("Quadra, campo ou equipamento de ginástica");
    }
    if (props.permanencia === true) {
        tiposPresentes.push("Banco");
    }
    if (props.iluminacao === true) {
        tiposPresentes.push("Iluminação");
    }
    const textoEquipamentos = tiposPresentes.length > 0
        ? tiposPresentes.join(", ")
        : "nenhum equipamento mapeado";

    caixa.appendChild(criarLinhaPopup("Espaço", nome));
    caixa.appendChild(criarLinhaPopup("Área", areaTexto));
    caixa.appendChild(criarLinhaPopup("Faixa de área", faixaArea));
    caixa.appendChild(criarLinhaPopup("Equipamentos mapeados", textoEquipamentos));
    return caixa;
}

// Aplica a visão e a leitura selecionadas às camadas do mapa, resumo e legenda.
function aplicarVisao(map, resumoDados, conv, estado, elementos) {
    const ehEquip = estado.visao === "equipamentos";
    elementos.subcontroles.hidden = !ehEquip;

    if (estado.visao === "faixas") {
        map.setPaintProperty("setores-circulos", "circle-color", expressaoCorFaixa("faixa", conv));
        map.setPaintProperty("espacos", "fill-color", expressaoCorEspacos(null));
        map.setLayoutProperty("espacos-contorno", "visibility", "none");
        map.setLayoutProperty("contorno-fcu-halo", "visibility", "none");
        map.setLayoutProperty("contorno-fcu", "visibility", "none");
    } else if (estado.visao === "renda") {
        map.setPaintProperty("setores-circulos", "circle-color", expressaoCorRenda(conv));
        map.setPaintProperty("espacos", "fill-color", expressaoCorEspacos(null));
        map.setLayoutProperty("espacos-contorno", "visibility", "none");
        map.setLayoutProperty("contorno-fcu-halo", "visibility", "visible");
        map.setLayoutProperty("contorno-fcu", "visibility", "visible");
    } else {
        const ehDois = estado.leituraEquip === "dois";
        const campoFaixa = ehDois ? "faixa_c" : "faixa_b";
        const minTipos = ehDois ? MIN_TIPOS_DOIS : MIN_TIPOS_UM;
        map.setPaintProperty("setores-circulos", "circle-color", expressaoCorFaixa(campoFaixa, conv));
        map.setPaintProperty("espacos", "fill-color", expressaoCorEspacos(minTipos));
        map.setFilter("espacos-contorno", ["<", ["coalesce", ["get", "tipos"], 0], minTipos]);
        map.setLayoutProperty("espacos-contorno", "visibility", "visible");
        map.setLayoutProperty("contorno-fcu-halo", "visibility", "none");
        map.setLayoutProperty("contorno-fcu", "visibility", "none");
    }

    atualizarLinhaResumo(elementos.resumo, resumoDados, conv, estado);
    atualizarLegendaCores(elementos.blocoCores, conv, estado);
}

// Inicializa o mapa interativo, os seletores, a legenda sincronizada e os popups.
async function iniciarMapa() {
    const mapaEl = document.getElementById("mapa");
    if (!mapaEl) {
        return;
    }

    let resumoDados;
    let setores;
    let contornoFcu;
    let espacos;
    let limite;
    try {
        [resumoDados, setores, contornoFcu, espacos, limite] = await Promise.all([
            carregarJson("data/resumo_indicadores.json"),
            carregarJson("data/pontos_setores.geojson"),
            carregarJson("data/contorno_fcu.geojson"),
            carregarJson("data/espacos.geojson"),
            carregarJson("data/limite_municipal.geojson")
        ]);
    } catch {
        mostrarErroMapa(mapaEl);
        return;
    }

    const conv = construirConvencoes(resumoDados);
    const caixaLimite = calcularCaixaLimite(limite);
    const maxPessoas = obterMaxPessoas(setores);
    const valoresChave = calcularValoresChave(maxPessoas);
    const estado = {
        visao: "faixas",
        leituraEquip: "um"
    };

    const resumoEl = document.createElement("p");
    resumoEl.className = "mapa-resumo";
    resumoEl.setAttribute("aria-live", "polite");

    const legendaEl = document.createElement("div");
    legendaEl.className = "mapa-legenda";
    const blocoCoresEl = document.createElement("div");
    blocoCoresEl.className = "mapa-legenda-bloco";
    const blocoTamanhoEl = document.createElement("div");
    blocoTamanhoEl.className = "mapa-legenda-bloco";
    const notaLimiteEl = document.createElement("p");
    notaLimiteEl.className = "mapa-legenda-nota mapa-legenda-nota-limite";
    notaLimiteEl.textContent = "Praças e parques logo além do limite municipal também entram no mapa, porque podem ser os mais próximos de setores na divisa.";
    legendaEl.appendChild(blocoCoresEl);
    legendaEl.appendChild(blocoTamanhoEl);
    legendaEl.appendChild(notaLimiteEl);

    let map;
    const popup = new maplibregl.Popup({
        closeButton: true,
        closeOnClick: false
    });

    const controlesEl = criarGrupoRadios(
        "mapa-controles",
        "visao-mapa",
        "Escolha a leitura do mapa",
        [
            { valor: "faixas", rotulo: "Faixas de proximidade" },
            { valor: "renda", rotulo: "Renda e proximidade" },
            { valor: "equipamentos", rotulo: "Só espaços com equipamento mapeado" }
        ],
        estado.visao,
        (novaVisao) => {
            estado.visao = novaVisao;
            popup.remove();
            if (map && map.isStyleLoaded()) {
                aplicarVisao(map, resumoDados, conv, estado, elementos);
            }
        }
    );

    const subcontrolesEl = criarGrupoRadios(
        "mapa-subcontroles",
        "leitura-equipamento",
        "Exigência de equipamentos mapeados",
        [
            { valor: "um", rotulo: "Ao menos 1 tipo de equipamento mapeado" },
            { valor: "dois", rotulo: "2 ou mais tipos" }
        ],
        estado.leituraEquip,
        (novaLeitura) => {
            estado.leituraEquip = novaLeitura;
            popup.remove();
            if (map && map.isStyleLoaded()) {
                aplicarVisao(map, resumoDados, conv, estado, elementos);
            }
        }
    );
    subcontrolesEl.hidden = true;

    const elementos = {
        subcontroles: subcontrolesEl,
        resumo: resumoEl,
        blocoCores: blocoCoresEl
    };

    const pai = mapaEl.parentNode;
    pai.insertBefore(controlesEl, mapaEl);
    pai.insertBefore(subcontrolesEl, mapaEl);
    pai.insertBefore(resumoEl, mapaEl);
    pai.insertBefore(legendaEl, mapaEl.nextSibling);

    const estilo = criarEstiloMapa(
        { limite, espacos, contornoFcu, setores },
        conv
    );

    map = new maplibregl.Map({
        container: mapaEl,
        style: estilo,
        bounds: caixaLimite,
        fitBoundsOptions: {
            padding: MARGEM_ENQUADRAMENTO
        },
        attributionControl: false,
        dragRotate: false,
        pitchWithRotate: false,
        touchPitch: false
    });

    map.touchZoomRotate.disableRotation();
    if (map.keyboard && typeof map.keyboard.disableRotation === "function") {
        map.keyboard.disableRotation();
    }

    map.addControl(
        new maplibregl.AttributionControl({
            compact: false,
            customAttribution: "© contribuidores do <a href=\"https://www.openstreetmap.org/copyright\" target=\"_blank\" rel=\"noopener\">OpenStreetMap</a>; IBGE, Censo Demográfico 2022"
        })
    );
    map.addControl(new maplibregl.NavigationControl({ showCompass: false }));

    let zoomInicial = map.getZoom();
    let raioMaxInicial = (PROPORCAO_DIAMETRO_MAX * mapaEl.clientWidth) / 2;

    map.on("load", () => {
        map.fitBounds(caixaLimite, {
            padding: MARGEM_ENQUADRAMENTO,
            duration: 0
        });
        zoomInicial = map.getZoom();
        raioMaxInicial = (PROPORCAO_DIAMETRO_MAX * mapaEl.clientWidth) / 2;

        map.setPaintProperty(
            "setores-circulos",
            "circle-radius",
            expressaoRaioCirculo(maxPessoas, raioMaxInicial, zoomInicial)
        );
        aplicarVisao(map, resumoDados, conv, estado, elementos);
        atualizarChaveTamanho(
            blocoTamanhoEl,
            valoresChave,
            maxPessoas,
            raioMaxInicial,
            zoomInicial,
            map.getZoom()
        );
    });

    map.on("zoom", () => {
        atualizarChaveTamanho(
            blocoTamanhoEl,
            valoresChave,
            maxPessoas,
            raioMaxInicial,
            zoomInicial,
            map.getZoom()
        );
    });

    map.on("mousemove", (evento) => {
        const feicoes = map.queryRenderedFeatures(evento.point, {
            layers: ["setores-circulos", "espacos"]
        });
        map.getCanvas().style.cursor = feicoes.length > 0 ? "pointer" : "";
    });

    map.on("click", (evento) => {
        const feicoes = map.queryRenderedFeatures(evento.point, {
            layers: ["setores-circulos", "espacos"]
        });
        if (feicoes.length === 0) {
            popup.remove();
            return;
        }

        // Prioriza o círculo do setor quando sobreposto ao polígono de um espaço.
        const feicaoSetor = feicoes.find((item) => item.layer.id === "setores-circulos");
        if (feicaoSetor) {
            const coords = feicaoSetor.geometry && feicaoSetor.geometry.type === "Point"
                ? feicaoSetor.geometry.coordinates
                : evento.lngLat;
            popup
                .setLngLat(coords)
                .setDOMContent(criarConteudoPopupSetor(feicaoSetor.properties || {}, conv, estado))
                .addTo(map);
            return;
        }

        const feicaoEspaco = feicoes[0];
        popup
            .setLngLat(evento.lngLat)
            .setDOMContent(criarConteudoPopupEspaco(feicaoEspaco.properties || {}))
            .addTo(map);
    });
}

iniciarMapa();
