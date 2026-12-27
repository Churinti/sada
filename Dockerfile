FROM python:3.10-slim

# Instala compilação nativa leve para dependências em C do Tree-sitter
RUN apt-get update && apt-get install -y --no-install-recommends build-essential git && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Aloca e faz cache da camada de pacotes pip
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
RUN pip install --no-cache-dir -r requirements.txt

# Copia os módulos e componentes de código do projeto
COPY . /app

# Configura o CLI Python nativo como o ponto de entrada soberano
ENTRYPOINT ["python", "cli.py"]
