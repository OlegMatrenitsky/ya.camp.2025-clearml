# Файлы стенда ClearML

Папка кладётся в корень репозитория ya.camp.2025-clearml. Порядок действий описан в пошаговой инструкции.

- init.sh: создаёт .env и пользователя ClearML
- server.override.yml: настройки сервера и агента
- serving.override.yml, triton.override.yml: Serving, мониторинг, интерфейс, Triton
- upload_dataset.py, train_tfidf.py, train_onnx.py: данные и обучение
- serving/: код обработки запросов
- quality_check.py: проверка точности на размеченных отзывах
- monitoring/: Prometheus, правила алертов, Alertmanager
