FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -i https://mirrors.aliyun.com/pypi/simple/ -r requirements.txt

COPY . .
EXPOSE 8090

CMD ["uvicorn", "app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8090"]
