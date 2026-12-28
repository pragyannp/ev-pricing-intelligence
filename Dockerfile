# docker build -t ev-pricing .
# docker run --rm -p 8000:8000 ev-pricing                                                        (the web service, with the trained agent)
# docker run --rm -v ./data/raw:/app/data/raw:ro -v ev:/app/artifacts ev-pricing all              (read, measure, train and examine)
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends g++ libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV EV_HOME=/app PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN pip install --no-cache-dir --no-deps -e . && useradd --create-home app && mkdir -p artifacts reports && chown -R app artifacts reports
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health')"
ENTRYPOINT ["python", "-m", "ev_pricing"]
CMD ["serve", "--host", "0.0.0.0"]
