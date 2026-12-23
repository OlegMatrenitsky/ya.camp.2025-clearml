#!/usr/bin/env bash
# Создаёт stand/.env и stand/config/apiserver.conf со случайными ключами и паролями.
# Запуск: ./stand/init.sh <IP сервера>
set -euo pipefail
cd "$(dirname "$0")"
HOST_IP="${1:?Укажите IP сервера: ./stand/init.sh 192.168.1.50}"
[ -e .env ] && { echo "stand/.env уже есть: удалите его, если хотите создать заново"; exit 1; }
rnd() { openssl rand -hex "$1"; }
ADMIN_PASSWORD="$(rnd 8)"
umask 077
cat > .env <<EOF
HOST_IP=${HOST_IP}
CLEARML_WEB_HOST=http://${HOST_IP}:8080
CLEARML_API_HOST=http://${HOST_IP}:8008
CLEARML_FILES_HOST=http://${HOST_IP}:8081
# Ключи агента: сервер узнаёт их при старте
CLEARML_AGENT_ACCESS_KEY=$(rnd 15 | tr a-f A-F)
CLEARML_AGENT_SECRET_KEY=$(rnd 32)
# Нужны только для закрытого репозитория (токен с правом чтения)
CLEARML_AGENT_GIT_USER=
CLEARML_AGENT_GIT_PASS=
# Этап 6: ключи из веб-интерфейса и ID сервиса
CLEARML_API_ACCESS_KEY=
CLEARML_API_SECRET_KEY=
CLEARML_SERVING_TASK_ID=
# Grafana, логин admin
GRAFANA_PASSWORD=$(rnd 8)
EOF
mkdir -p config
cat > config/apiserver.conf <<EOF
auth {
    fixed_users {
        enabled: true
        pass_hashed: false
        users: [
            { username: "admin", password: "${ADMIN_PASSWORD}", name: "Admin" }
        ]
    }
}
EOF
chmod 644 config/apiserver.conf && chmod 755 config
echo "Готово. Вход в ClearML: admin / ${ADMIN_PASSWORD}"
