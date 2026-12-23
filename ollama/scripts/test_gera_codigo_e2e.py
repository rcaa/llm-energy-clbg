#!/usr/bin/env python3
"""
Testes de integração ponta a ponta para ollama/gera_codigo.sh usando um
servidor HTTP mock do Ollama (sem depender de modelos locais ou rede).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OLLAMA_DIR = os.path.dirname(SCRIPT_DIR)
GERA_CODIGO_SH = os.path.join(OLLAMA_DIR, "gera_codigo.sh")
EXTRAIR_CODIGO_PY = os.path.join(SCRIPT_DIR, "extrair_codigo.py")


def find_bash() -> str:
    """Encontra um executável bash funcional (Linux/macOS ou Windows Git Bash)."""
    if sys.platform == "win32":
        candidates = [
            r"C:\Program Files\Git\bin\bash.exe",
            r"C:\Program Files\Git\usr\bin\bash.exe",
        ]
        for path in candidates:
            if os.path.exists(path):
                return path
    found = shutil.which("bash")
    if found:
        return found
    raise RuntimeError("bash não encontrado no ambiente de teste")


class _MockOllamaState:
    def __init__(self, models: list[str], responses_by_lang: dict[str, str]):
        self.models = models
        self.responses_by_lang = responses_by_lang
        self.requests: list[dict] = []


def start_mock_ollama(state: _MockOllamaState) -> tuple[HTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            pass

        def do_GET(self):
            if self.path == "/api/tags":
                body = json.dumps(
                    {"models": [{"name": f"{m}:latest"} for m in state.models]}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            if self.path == "/api/generate":
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                state.requests.append(payload)

                system_txt = payload.get("system", "")
                if "C++" in system_txt:
                    lang = "cpp"
                elif "Java" in system_txt:
                    lang = "java"
                else:
                    lang = "python"

                resp_text = state.responses_by_lang[lang]
                body = json.dumps(
                    {
                        "model": payload.get("model"),
                        "response": resp_text,
                        "done": True,
                        "done_reason": "stop",
                        "prompt_eval_count": 100,
                        "eval_count": 40,
                        "total_duration": 50000000,
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


class TestGeraCodigoEndToEnd(unittest.TestCase):
    def setUp(self):
        self.bash = find_bash()
        self.tmpdir = tempfile.mkdtemp(prefix="test_gera_codigo_")
        # Monta uma estrutura isolada equivalente a ollama/
        os.makedirs(os.path.join(self.tmpdir, "scripts"), exist_ok=True)
        shutil.copy2(GERA_CODIGO_SH, os.path.join(self.tmpdir, "gera_codigo.sh"))
        shutil.copy2(
            EXTRAIR_CODIGO_PY,
            os.path.join(self.tmpdir, "scripts", "extrair_codigo.py"),
        )

        # Lista de aprovados (sem quebra de linha final de propósito, para testar EOF)
        aprovados_dir = os.path.join(self.tmpdir, "prompts-aprovados", "pidigits")
        os.makedirs(aprovados_dir, exist_ok=True)
        with open(
            os.path.join(aprovados_dir, "ministral-3.3b.txt"),
            "w",
            encoding="utf-8",
            newline="\n",
        ) as f:
            f.write(
                "# comentario ignorado\n"
                "cot/temp_0/python\n"
                "cot/temp_0.7/cpp\n"
                "fewshot/temp_0/java"
            )

        # Prompts de entrada (um com <think> e preâmbulo)
        prompts = {
            ("cot", "temp_0", "python.txt"): (
                "<think>internal notes</think>\nIntro\n"
                "### Prompt Structure\nImplement pidigits in Python.\n"
            ),
            ("cot", "temp_0.7", "cpp.txt"): (
                "### Prompt Structure\nImplement pidigits in C++.\n"
            ),
            ("fewshot", "temp_0", "java.txt"): (
                "### Prompt Structure\nImplement pidigits in Java.\n"
            ),
        }
        for (strat, temp, fname), content in prompts.items():
            d = os.path.join(
                self.tmpdir, "outputs", "pidigits", "ministral-3.3b", strat, temp
            )
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, fname), "w", encoding="utf-8", newline="\n") as f:
                f.write(content)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_end_to_end_extraction_and_metadata(self):
        state = _MockOllamaState(
            models=["codegemma-7b-temp0", "codegemma-7b-temp07"],
            responses_by_lang={
                "python": (
                    "<think>let's draft</think>\n"
                    "Run with:\n```bash\npython3 pidigits.py 30\n```\n"
                    "Implementation:\n"
                    "   ```python\n"
                    "   import sys\n"
                    "   print(sys.argv[1])\n"
                    "   ```\n"
                ),
                # Resposta somente em prosa Markdown (deve virar EXTRACTION_FAILED)
                "cpp": (
                    "**Chain-of-Thought Reasoning**\n"
                    "1. **Step one**: Use arbitrary precision.\n"
                    "2. **Step two**: Format output.\n"
                ),
                "java": (
                    "Here is the code:\n```java\n"
                    "public class Pidigits {\n"
                    "    public static void main(String[] args) {\n"
                    "        System.out.println(args[0]);\n"
                    "    }\n"
                    "}\n```\n"
                ),
            },
        )
        server, base_url = start_mock_ollama(state)
        try:
            env = os.environ.copy()
            env["OLLAMA_HOST"] = base_url
            proc = subprocess.run(
                [self.bash, "gera_codigo.sh", "pidigits", "ministral-3.3b", "codegemma-7b"],
                cwd=self.tmpdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
        finally:
            server.shutdown()
            server.server_close()

        self.assertEqual(proc.returncode, 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")
        self.assertEqual(len(state.requests), 3)

        # Verifica envio de system prompt e remoção de <think> no request de Python
        py_req = state.requests[0]
        self.assertEqual(py_req["model"], "codegemma-7b-temp0")
        self.assertIn("Python", py_req["system"])
        self.assertNotIn("<think>", py_req["prompt"])

        # Verifica saída Python (dedent + ignorou bash e think)
        py_dir = os.path.join(
            self.tmpdir, "codigo-final", "pidigits", "codegemma-7b", "cot", "temp_0"
        )
        with open(os.path.join(py_dir, "pidigits.py"), encoding="utf-8") as f:
            py_code = f.read()
        self.assertEqual(py_code.strip(), "import sys\nprint(sys.argv[1])")
        self.assertTrue(os.path.exists(os.path.join(py_dir, "pidigits.raw.txt")))
        with open(os.path.join(py_dir, "pidigits.meta.json"), encoding="utf-8") as f:
            py_meta = json.load(f)
        self.assertEqual(py_meta["extraction_status"], "ok")
        self.assertEqual(py_meta["extraction_method"], "fenced_lang_match")
        self.assertTrue(py_meta["had_think_block"])

        # Verifica saída C++ (prosa -> EXTRACTION_FAILED + raw preservado)
        cpp_dir = os.path.join(
            self.tmpdir, "codigo-final", "pidigits", "codegemma-7b", "cot", "temp_0.7"
        )
        with open(os.path.join(cpp_dir, "pidigits.cpp"), encoding="utf-8") as f:
            cpp_code = f.read()
        self.assertIn("EXTRACTION_FAILED:", cpp_code)
        with open(os.path.join(cpp_dir, "pidigits.raw.txt"), encoding="utf-8") as f:
            self.assertIn("Chain-of-Thought Reasoning", f.read())
        with open(os.path.join(cpp_dir, "pidigits.meta.json"), encoding="utf-8") as f:
            cpp_meta = json.load(f)
        self.assertEqual(cpp_meta["extraction_status"], "no_code_found")

        # Verifica última linha sem newline (Java)
        java_dir = os.path.join(
            self.tmpdir, "codigo-final", "pidigits", "codegemma-7b", "fewshot", "temp_0"
        )
        with open(os.path.join(java_dir, "pidigits.java"), encoding="utf-8") as f:
            self.assertIn("public class Pidigits", f.read())

    def test_aborts_cleanly_when_model_is_missing(self):
        state = _MockOllamaState(
            models=["only-temp0-installed"],
            responses_by_lang={},
        )
        server, base_url = start_mock_ollama(state)
        try:
            env = os.environ.copy()
            env["OLLAMA_HOST"] = base_url
            proc = subprocess.run(
                [self.bash, "gera_codigo.sh", "pidigits", "ministral-3.3b", "codegemma-7b"],
                cwd=self.tmpdir,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
        finally:
            server.shutdown()
            server.server_close()

        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("modelo nao instalado", proc.stdout + proc.stderr)
        self.assertEqual(len(state.requests), 0)


if __name__ == "__main__":
    unittest.main()
