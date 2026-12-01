#!/bin/bash
# Minthe Trainer 容器入口
# umask 000：之後所有新建的檔案/資料夾預設 666/777，Docker 外的普通使用者也能讀寫 (取代手動 chmod 777)
umask 000

export MINTHE_ROOT="${MINTHE_ROOT:-/root/workspace}"
export HF_HOME="${HF_HOME:-$MINTHE_ROOT/.hf_home}"
mkdir -p "$MINTHE_ROOT/models" "$MINTHE_ROOT/datas" "$MINTHE_ROOT/runs" "$HF_HOME"

# 掛載進來的舊檔案 (例如以前用 root 跑出來的模型) 也一併開放權限
if [ "${fix_permissions:-1}" = "1" ]; then
    echo "系統訊息：正在開放 $MINTHE_ROOT 的讀寫權限..."
    python3 -c "import sys; sys.path.insert(0, '/opt/minthe'); from minthe_common import open_permissions; open_permissions('$MINTHE_ROOT')"
fi

echo "Minthe Trainer 已啟動：http://0.0.0.0:${port:-7870}"
exec python3 /opt/minthe/server.py
