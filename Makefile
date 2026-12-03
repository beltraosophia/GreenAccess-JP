.PHONY: env notebooks test serve

env:
	uv sync
	uv run python -m ipykernel install --user --name greenaccess-jp --display-name "GreenAccess-JP (uv)"

notebooks:
	uv run jupyter nbconvert --to notebook --execute --inplace notebooks/1.0-scb-ingestao-limpeza-censo.ipynb
	uv run jupyter nbconvert --to notebook --execute --inplace notebooks/2.0-scb-inventario-osm-pracas-parques.ipynb
	uv run jupyter nbconvert --to notebook --execute --inplace notebooks/3.0-scb-proximidade-setores-espacos.ipynb
	uv run jupyter nbconvert --to notebook --execute --inplace notebooks/4.0-scb-indicadores-idade-fcu-bairros.ipynb
	uv run jupyter nbconvert --to notebook --execute --inplace notebooks/5.0-scb-proximidade-por-renda.ipynb
	uv run jupyter nbconvert --to notebook --execute --inplace notebooks/6.0-scb-equipamentos-mapeados-osm.ipynb

test:
	uv run pytest
	uv run ruff check .

serve:
	uv run python -m http.server -d docs

