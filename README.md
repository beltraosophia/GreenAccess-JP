# GreenAccess-JP

Este trabalho mede a proximidade da população urbana de João Pessoa (PB) a praças e parques mapeados no OpenStreetMap, em linha reta até a borda do espaço, cruzada com o Censo Demográfico 2022 do IBGE; trata-se de uma análise descritiva, que não mede acessibilidade nem testa causas.

## Sobre o nome

O nome "GreenAccess" é herança de um escopo anterior que previa o uso de cobertura vegetal. No escopo atual, a medida restringe-se apenas a praças e parques mapeados no OpenStreetMap; matas, reservas e unidades de conservação fora das tags consideradas ficam fora da medida, o que constitui uma limitação do recorte adotado, e não um erro.

## Perguntas

1. Qual é a proximidade da população urbana de João Pessoa a praças e parques mapeados no OpenStreetMap nos limiares de 400 m e 800 m, no total municipal e nos recortes por idade (0 a 14 anos e 60 anos ou mais), por Favelas e Comunidades Urbanas e por bairro?
2. Como a proximidade a praças e parques mapeados no OpenStreetMap se distribui segundo a renda do responsável por quintil (incluindo o recorte de Favelas e Comunidades Urbanas)?
3. Quais equipamentos aparecem mapeados nos espaços no OpenStreetMap e qual é a proximidade considerando apenas os espaços com equipamento mapeado?

## Principais resultados

<!-- RESULTADOS:INICIO -->
Na base de 833.387 pessoas em 1.744 setores urbanos com moradores e frente ao inventário de 224 espaços:

- **Até 400 m:** 442.741 pessoas (53,13%).
- **De 400 a 800 m:** 250.086 pessoas (30,01%).
- **Acima de 800 m:** 140.560 pessoas (16,87%).
- **Acima de 400 m:** 390.646 pessoas (46,87%).

A medida é descritiva e todos os valores vêm dos notebooks do repositório.
<!-- RESULTADOS:FIM -->

## Dados e fontes

- **IBGE — Censo Demográfico 2022:** malha de setores censitários e agregados por setor de demografia e de renda do responsável (dicionários de dados disponíveis em `references/`).
- **OpenStreetMap:** consulta Overpass com data de referência 2026-11-03. Contém dados do OpenStreetMap, © colaboradores do OpenStreetMap, disponíveis sob a Open Database License (ODbL) 1.0, https://www.openstreetmap.org/copyright.
- **Prefeitura Municipal de João Pessoa — Filipeia (mapa de fevereiro de 2021):** cadastro citado apenas na checagem pontual descrita nas limitações. Os arquivos dessa checagem não estão no repositório e a licença desses dados não foi verificada.

Os dados brutos não são versionados neste repositório e são baixados pelo código.

## Como reproduzir

Requisitos: Python 3.12 (`.python-version`, `requires-python = ">=3.12"` em `pyproject.toml`) e `uv`.

1. Instalar as dependências do ambiente:

```bash
uv sync
```

O alvo `make env` do `Makefile` executa `uv sync` e registra o kernel Jupyter correspondente.

2. Executar os seis notebooks em ordem:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/1.0-scb-ingestao-limpeza-censo.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/2.0-scb-inventario-osm-pracas-parques.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/3.0-scb-proximidade-setores-espacos.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/4.0-scb-indicadores-idade-fcu-bairros.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/5.0-scb-proximidade-por-renda.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/6.0-scb-equipamentos-mapeados-osm.ipynb
```

Notebooks, na ordem de execução:

1. `notebooks/1.0-scb-ingestao-limpeza-censo.ipynb` — Qual é a base válida de setores urbanos, população, faixas etárias, Favelas e Comunidades Urbanas e sigilo censitário em João Pessoa no Censo 2022?
2. `notebooks/2.0-scb-inventario-osm-pracas-parques.ipynb` — Quais praças e parques mapeados no OpenStreetMap compõem o inventário principal (área mínima de 500 m²) e como se distribuem por faixa de área?
3. `notebooks/3.0-scb-proximidade-setores-espacos.ipynb` — Qual é a proximidade em linha reta da população e do território urbano de João Pessoa aos espaços do inventário nos limiares de 400 m e 800 m?
4. `notebooks/4.0-scb-indicadores-idade-fcu-bairros.ipynb` — Como a proximidade nos limiares de 400 m e 800 m varia por idade (0 a 14 anos e 60 anos ou mais), em Favelas e Comunidades Urbanas e entre os bairros do município?
5. `notebooks/5.0-scb-proximidade-por-renda.ipynb` — Como a proximidade se distribui entre os quintis de rendimento médio mensal do responsável pelo domicílio, no total municipal e nas Favelas e Comunidades Urbanas?
6. `notebooks/6.0-scb-equipamentos-mapeados-osm.ipynb` — Quais equipamentos aparecem mapeados nos espaços do inventário no OpenStreetMap e qual é a proximidade considerando apenas os espaços com equipamento mapeado?

3. Gerar os arquivos do site (`docs/data/` e `docs/figures/`) com o notebook 7.0, que depende das saídas dos notebooks 1.0 a 6.0 e dos dados em `data/`:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/7.0-scb-exportacao-webgis.ipynb
```

4. Executar a suíte de testes e a verificação de lint (também reunidos no alvo `make test`):

```bash
uv run pytest
uv run ruff check .
```

Em um clone sem a pasta `data/`, três testes que dependem dos dados reais são pulados (`test_dados_reais_diagnostico_extremos`, `test_dados_reais_camada_proximidade` e `test_setores_fora_da_area_urbana_dados_reais`), e o notebook 7.0 exige os notebooks 1.0 a 6.0 executados.

## Site

O site estático fica em `docs/` e é publicado pelo GitHub Pages (branch `main`, pasta `/docs`). Para vê-lo no computador, sirva a pasta por HTTP a partir da raiz do repositório:

```bash
uv run python -m http.server -d docs 8000
```

Depois abra `http://localhost:8000`. O mapa usa módulos ES e `fetch`, que não funcionam quando a página é aberta como arquivo (`file://`).

A página não faz requisições externas em tempo de execução: o Tufte CSS e o MapLibre GL JS ficam em `docs/vendor/`, com versões fixadas e os hashes SHA-256 dos arquivos nos arquivos `LEIAME` dessa pasta. Os números do texto vêm de `docs/data/resumo_indicadores.json` e de `docs/data/bairros.json`. A checagem pontual com os parques municipais (Filipeia) é citada como tal e não é reproduzida por este repositório.

## Convenções do trabalho

- **Limiares de distância:** 400 m e 800 m (distância euclidiana em linha reta do ponto representativo do setor até a borda do espaço mais próximo).
- **Área mínima dos espaços:** 500 m².
- **Faixas de área:** 500 a menos de 2.500 m²; 2.500 a menos de 10.000 m²; 10.000 m² ou mais.
- **Faixa de associação para equipamentos mapeados:** 15 m.

## Limitações

1. A distância do ponto representativo vale para toda a população do setor: setores extensos podem ter moradores mais próximos ou mais distantes do espaço do que o ponto indica; na sensibilidade com centróide, setores mudam de faixa e alguns centróides caem fora do polígono, exigindo fallback.
2. As medianas e demais estatísticas de distância calculadas diretamente entre setores não são ponderadas por população; medem dispersão espacial entre setores, e não a exposição média da população.
3. Setores com ponto representativo no interior do espaço têm distância 0,0 m atribuída.
4. Manchas do inventário incluídas por regra de nome (prefixo "Praça") impactam a proximidade local; sem elas, setores específicos mudam de faixa no limiar de 400 m.
5. Espaços descartados por critério de tag (como o Jardim Botânico Benjamin Maranhão, etiquetado como `leisure=garden`) não integram o inventário principal; sua inclusão como sensibilidade altera a faixa de 2 setores (684 pessoas). Em checagem pontual, o parque municipal Arruda Câmara (BICA) também foi descartado por tag, porque 94,29% da sua área coincide com um polígono etiquetado `tourism=zoo`; isso não foi testado como sensibilidade.
6. O inventário depende estritamente do que foi mapeado no OpenStreetMap como polígono fechado ou multipolígono; nós pontuais e vias lineares sem polígono associado não integram o cálculo de distância até a borda.
7. Setores sem moradores entram no cálculo geométrico de distâncias entre setores, mas possuem população zero e não afetam os totais nem as proporções ponderadas de população.
8. O diagnóstico dos setores com maiores distâncias mínimas, feito na etapa de indicadores por bairro, mostra os candidatos excluídos mais próximos de cada bairro extremo, mas não indica se o espaço não existe, se não foi mapeado ou se não foi cadastrado.
9. Setores com distâncias extremas listados na etapa de proximidade (como Barra de Gramame e Mumbaba) são aprofundados na etapa de indicadores por bairro.
10. A métrica adotada é de distância euclidiana em linha reta (proximidade geométrica), não de acessibilidade real por rede viária ou caminhabilidade com barreiras físicas urbanas.
11. Matas, reservas e unidades de conservação fora das tags do inventário não entram na medida, de modo que setores próximos a elas podem aparecer acima de 800 m. A medida é proximidade a praça ou parque mapeado no OpenStreetMap, não a cobertura vegetal; essas ocorrências são examinadas na etapa de indicadores por bairro.
12. Os 4 setores não urbanos da malha municipal (31,62 km²) ficam fora da base de proximidade e aparecem em branco, com contorno cinza, no mapa de território. Nos mapas de círculos, setor sem moradores ou pouco habitado aparece sem círculo ou com círculo pequeno, porque a área do círculo representa pessoas e não a extensão do setor.
13. No mapa de território, a base inclui os setores urbanos sem moradores, porque o mapa mede extensão de solo urbano. Nas figuras de população, a base são os setores com moradores. Os percentuais de território e de pessoas medem coisas diferentes e não devem ser comparados como se fossem a mesma base.
14. Oito bairros têm 80% ou mais da população acima de 800 m de uma praça ou parque mapeado no OpenStreetMap: Mumbaba, Muçumagro, Indústrias, Portal do Sol, Distrito Industrial, Barra de Gramame, Penha e Mussuré. Juntos, reúnem 56.099 das 140.560 pessoas acima de 800 m (39,9%), e nenhum espaço do inventário fica perto deles. O cadastro municipal de praças (Filipeia) consultado também não registra praça em sete desses bairros, e Indústrias tem uma praça sem área; o cadastro é anterior a 2022 e não tem coordenadas das praças. Em seis dos oito bairros, o parque municipal mais próximo fica a 1,5 km ou mais (de 1.512 m a 6.249 m). O diagnóstico não mostra se o espaço não existe, se não foi mapeado ou se não foi cadastrado; a distância foi recalculada de forma independente e confere. Checagem pontual, não reproduzida por este repositório: ao incluir os 11 parques municipais, o total acima de 800 m cai 1,38 pp (de 16,87% para 15,49%); Penha e Portal do Sol mudam e os outros seis bairros não. Seis dos 11 parques municipais não aparecem no inventário nem entre os descartados, e a causa não foi medida.
15. A renda é a média mensal do responsável com rendimento no setor (leitura ecológica: não descreve pessoas nem famílias). Os 37 setores sob sigilo de renda (3.814 pessoas, 0,46% do total) e os 30 setores sem moradores ficam fora dos quintis. Cada quintil reúne cerca de 20% das pessoas da base, com desvio máximo de 0,03 pp. O percentual acima de 800 m por quintil não cai de forma contínua com a renda: é maior no 2º quintil (29,41%) que no 1º (23,21%). Nas Favelas e Comunidades Urbanas, o 3º, o 4º e o 5º quintil têm poucas pessoas (1.608, 656 e 16), e os percentuais desses grupos variam muito; a figura mostra a base ao lado de cada barra. Os dados descrevem onde o percentual é maior e não testam por quê.
16. Nos equipamentos mapeados no OpenStreetMap, a ausência de registro não significa ausência de equipamento; há quatro tipos; a faixa de 15 m é convenção e, se a associação considerar apenas a interseção, o percentual de pessoas acima de 800 m passa de 49,0% para 52,7% quando contam só os espaços com ao menos um tipo de equipamento mapeado, e de 72,6% para 73,9% quando contam só os espaços com dois ou mais tipos; a iluminação mapeada dentro dos espaços é majoritariamente de quadras (6 de 8), que também contam como esporte; 45 de 529 elementos têm dois tipos. A leitura é descritiva, sem inferência causal.
17. Praças e parques logo além do limite municipal aparecem no mapa e entram no cálculo de distância, porque o inventário não é recortado ao município: dos 224 espaços, 26 ficam inteiramente fora do limite e nenhum o cruza. 107 setores com moradores (54.235 pessoas) têm como espaço mais próximo um espaço inteiramente fora do limite.
18. No mapa do site, a área do círculo representa pessoas, e círculos opacos de setores populosos podem cobrir praças pequenas e contornos. Setores sem moradores não têm círculo.

## Licença

O código deste repositório está licenciado sob a licença MIT (arquivo [LICENSE](LICENSE)). Os dados do OpenStreetMap seguem a Open Database License (ODbL) 1.0 e os dados do IBGE seguem a política de dados abertos do IBGE. O site em `docs/` usa Tufte CSS (licença MIT) e MapLibre GL JS 6.19.0 (licença BSD-3-Clause), ambos em `docs/vendor/` com as respectivas licenças preservadas.

Os logos do Future Tech Leaders, da AEB, do SDG AI Lab, do ICPSD e do UNDP pertencem às respectivas instituições e não estão sob a licença MIT.

## Autoria

Sophia de Carvalho Beltrão, Space Tech Bootcamp 2026.
