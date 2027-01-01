# One HarmoniFL hospital node (or the coordinator) in a container. CPU-only torch.
# Build:  docker build -t harmonifl .
# Node:   docker run --rm -p 9001:9001 -v /path/to/network:/data/network:ro -v /path/to/ledgers:/ledgers \
#           -e HARMONIFL_NODE_TOKEN=... harmonifl node serve --network /data/network --hospital 1 \
#           --host 0.0.0.0 --port 9001 --ledger /ledgers/h1.jsonl
# Status: CI builds this image and runs docker-compose.yml (four synthetic hospitals + coordinator) to the end of training.
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY harmonifl ./harmonifl
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir . \
 && useradd --create-home --uid 1000 harmonifl
USER harmonifl
EXPOSE 9001
ENTRYPOINT ["harmonifl"]
CMD ["node", "serve", "--help"]
