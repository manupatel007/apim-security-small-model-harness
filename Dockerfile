FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml ./
COPY src ./src
COPY samples ./samples

RUN pip install --no-cache-dir .

# Example nightly run pointing at a sidecar or co-hosted Ollama/llama-server endpoint
ENTRYPOINT ["apim-auditor"]
CMD ["audit", "--openapi", "samples/openapi.yaml", "--policies", "samples/policies", "--backend", "ollama", "--model", "qwen2.5-coder:1.5b"]
