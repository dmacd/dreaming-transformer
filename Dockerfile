FROM docker.io/pytorch/pytorch@sha256:7b324d212a4450795b49edba9949b7cdc72429148a64e974334bfe5774d51385

ENV PYTHONDONTWRITEBYTECODE=1
WORKDIR /opt/dreaming-transformer
COPY pyproject.toml constraints-phase0.txt ./
COPY src/ src/
COPY economics/ economics/
RUN python -m pip install --no-cache-dir --constraint constraints-phase0.txt '.[test]'

