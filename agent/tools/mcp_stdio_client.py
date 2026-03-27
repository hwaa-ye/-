import json
import subprocess
import sys
import threading


class StdioMcpClient:
    def __init__(self, server_args: list[str]):
        self._server_args = server_args
        self._proc: subprocess.Popen[str] | None = None
        self._id_lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._next_id = 1

    def start(self) -> None:
        if self._proc and self._proc.poll() is None:
            return

        self._proc = subprocess.Popen(
            self._server_args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._rpc("initialize", {"client": {"name": "fei-da", "version": "0.1"}})

    def list_tools(self) -> list[dict]:
        self.start()
        result = self._rpc("tools/list", {})
        tools = result.get("tools")
        if isinstance(tools, list):
            return tools
        return []

    def call_tool(self, name: str, arguments: dict) -> str:
        self.start()
        result = self._rpc("tools/call", {"name": name, "arguments": arguments})
        content = result.get("content")
        if isinstance(content, list) and content:
            first = content[0]
            if isinstance(first, dict) and first.get("type") == "text":
                return str(first.get("text", ""))
        return json.dumps(result, ensure_ascii=False)

    def _rpc(self, method: str, params: dict) -> dict:
        if not self._proc or not self._proc.stdin or not self._proc.stdout:
            raise RuntimeError("MCP server process not started")

        with self._id_lock:
            req_id = self._next_id
            self._next_id += 1

        request = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        payload = json.dumps(request, ensure_ascii=False)

        with self._io_lock:
            self._proc.stdin.write(payload + "\n")
            self._proc.stdin.flush()

            while True:
                line = self._proc.stdout.readline()
                if line == "":
                    raise RuntimeError("MCP server closed stdout")
                line = line.strip()
                if not line:
                    continue
                resp = json.loads(line)
                if resp.get("id") == req_id:
                    if "error" in resp:
                        raise RuntimeError(str(resp["error"]))
                    return resp.get("result") or {}


def create_drone_tools_client() -> StdioMcpClient:
    return StdioMcpClient([sys.executable, "-u", "-m", "agent.tools.mcp_drone_server"])

