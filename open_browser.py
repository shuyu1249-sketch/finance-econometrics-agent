"""启动后端后自动打开浏览器（仅供 start.bat 使用）。

用法：python open_browser.py [等待秒数] [网址]
"""

import sys
import time
import urllib.request
import webbrowser
from pathlib import Path
from urllib.parse import quote

delay = 6.0
url = "http://127.0.0.1:8000/"

if len(sys.argv) > 1:
    try:
        delay = float(sys.argv[1])
    except ValueError:
        pass
if len(sys.argv) > 2:
    url = sys.argv[2]

# 一键启动时把固定账户凭证带给前端：不同浏览器/不同 localStorage 也能落到同一个账户。
# 前端读取 fma_token 后会写入 localStorage 并立即从地址栏移除，不会长期暴露在 URL 里。
token_file = Path(__file__).resolve().parent / ".fma_user_token"
try:
    fixed_token = token_file.read_text(encoding="utf-8").strip()
except OSError:
    fixed_token = ""
if fixed_token:
    sep = "&" if "?" in url else "?"
    url = url + sep + "fma_token=" + quote(fixed_token, safe="")


def wait_for_server(target_url, timeout=60.0):
    """等后端 /api/health 真正可用再打开浏览器，避免一键启动时先看到连接被拒绝。"""
    base = target_url.split("?", 1)[0].rstrip("/")
    health = base + "/api/health"
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health, timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


wait_for_server(url, max(60.0, delay))
try:
    webbrowser.open(url)
except Exception:  # 浏览器打不开也不影响后端运行
    pass
