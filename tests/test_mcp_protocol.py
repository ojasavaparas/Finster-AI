import json
import subprocess
import sys
import os

def send(proc, obj):
    proc.stdin.write((json.dumps(obj) + "\n").encode("utf-8"))
    proc.stdin.flush()
    line = proc.stdout.readline().decode("utf-8")
    assert line, "no response"
    return json.loads(line)

def test_tools_list_mcp():
    repo_root = os.path.dirname(os.path.dirname(__file__))
    proc = subprocess.Popen(
        [sys.executable, "-m", "rag_tool_server.mcp_server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=repo_root,
    )
    try:
        resp = send(proc, {"jsonrpc":"2.0","id":1,"method":"tools/list"})
        assert "result" in resp
        names = {t["name"] for t in resp["result"]["tools"]}
        assert {"rag.ingest", "rag.query", "rag.status"} <= names
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        proc.terminate()
        proc.wait(timeout=5)
