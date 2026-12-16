DBT = uv run dbt build --project-dir dbt --profiles-dir dbt

.PHONY: pipeline demo transform app test lint

pipeline:
	uv run python -m pipelines.extract_load
	$(MAKE) transform

demo:
	uv run python -m pipelines.extract_load --mock-espn
	$(MAKE) transform

transform:
	$(DBT)
	uv run python -m pipelines.outlook
	uv run python -m pipelines.recommend
	uv run python -m pipelines.monte_carlo

app:
	uv run streamlit run app/streamlit_app.py

test:
	uv run pytest -q

lint:
	uv run ruff check .
	uv run ruff format --check .
