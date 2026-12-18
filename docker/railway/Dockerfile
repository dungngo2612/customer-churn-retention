FROM python:3.14-slim
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 tzdata && rm -rf /var/lib/apt/lists/*
COPY requirements-demo.txt .
RUN pip install --no-cache-dir -r requirements-demo.txt
COPY src/ src/
COPY app-cua-toi/web/ app-cua-toi/web/
COPY data/telco_churn.csv data/telco_churn.csv
COPY artifacts/bundles/catboost-20261018T130222-seed42/ artifacts/bundles/catboost-20261018T130222-seed42/
ENTRYPOINT ["python","-c","import os,sys; os.path.isdir('/maildata') and os.chown('/maildata',10001,10001); os.setgroups([]); os.setgid(10001); os.setuid(10001); os.execvp(sys.argv[1],sys.argv[1:])"]
CMD ["sh","-c","exec python -m uvicorn churn_retention.entrypoints.tabler.public_demo:create_demo --factory --workers 1 --host 0.0.0.0 --port ${PORT:-8080} --proxy-headers --forwarded-allow-ips='*' --no-access-log"]
