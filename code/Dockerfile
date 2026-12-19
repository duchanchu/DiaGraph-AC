FROM python:3.12.10-slim-bookworm
WORKDIR study
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY code/diagraph_ac/*.py code/diagraph_ac/
COPY protocol/sweep.yaml protocol/published_cohort.json protocol/
COPY pyproject.toml study_context.json .
ENV PYTHONPATH=code PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
ENTRYPOINT ["python","-m","diagraph_ac"]
CMD ["--help"]
