FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir openenv-core>=0.2.1 pydantic fastapi uvicorn openai

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 7860

ENV PYTHONUNBUFFERED=1

CMD ["python", "server.py"]
