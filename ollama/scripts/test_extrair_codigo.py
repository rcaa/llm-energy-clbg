#!/usr/bin/env python3
"""Testes unitários para scripts/extrair_codigo.py."""
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import extrair_codigo as ec


class TestPreparePrompt(unittest.TestCase):
    def test_strips_think_and_preamble(self):
        raw = (
            "<think>raciocinio interno do qwen3</think>\n"
            "Aqui esta o prompt solicitado:\n\n"
            "### Prompt Structure\nImplement pidigits.\n\n"
            "### Variable Values\n- q = 1\n"
        )
        system, user = ec.prepare_prompt(raw, "python")
        self.assertIn("Python", system)
        self.assertIn("```python", system)
        self.assertTrue(user.startswith("### Prompt Structure"))
        self.assertNotIn("<think>", user)
        self.assertNotIn("Aqui esta o prompt", user)
        self.assertIn("### Variable Values", user)
        self.assertIn("Output Instructions:", user)


class TestExtractCode(unittest.TestCase):
    def test_ignores_think_block_and_picks_target_language_over_bash(self):
        resp = (
            "<think>\nExemplo errado:\n```python\nprint('wrong')\n```\n</think>\n"
            "First run it like this:\n"
            "```bash\npython3 pidigits.py 30\n```\n"
            "Here is the full implementation:\n"
            "```python\nimport sys\n\ndef main():\n    n = int(sys.argv[1])\n    print(n)\n\nmain()\n```\n"
        )
        res = ec.extract_code(resp, "python")
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.method, "fenced_lang_match")
        self.assertTrue(res.had_think_block)
        self.assertIn("def main():", res.code)
        self.assertNotIn("wrong", res.code)
        self.assertNotIn("python3 pidigits.py", res.code)

    def test_picks_full_program_over_small_cot_snippet(self):
        resp = (
            "Step 1: we need extract:\n"
            "```cpp\nint extract(int x) { return x; }\n```\n"
            "Final complete C++ program:\n"
            "```c++\n#include <iostream>\n#include <cstdlib>\n\n"
            "int main(int argc, char** argv) {\n"
            "    int n = std::atoi(argv[1]);\n"
            "    std::cout << n << std::endl;\n"
            "    return 0;\n"
            "}\n```\n"
        )
        res = ec.extract_code(resp, "cpp")
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.method, "fenced_lang_match")
        self.assertIn("#include <iostream>", res.code)
        self.assertIn("int main", res.code)

    def test_handles_indented_fence_and_dedents_python(self):
        resp = (
            "1. Solution:\n"
            "   ```python\n"
            "   import sys\n"
            "   def solve(n):\n"
            "       return n * 2\n"
            "   print(solve(int(sys.argv[1])))\n"
            "   ```\n"
        )
        res = ec.extract_code(resp, "python")
        self.assertEqual(res.status, "ok")
        self.assertTrue(res.code.startswith("import sys\n"))
        compile(res.code, "<test>", "exec")

    def test_handles_unclosed_truncated_fence(self):
        resp = (
            "Here is the Java code:\n"
            "```java\n"
            "public class Pidigits {\n"
            "    public static void main(String[] args) {\n"
            "        System.out.println(args[0]);\n"
        )
        res = ec.extract_code(resp, "java")
        self.assertEqual(res.status, "ok")
        self.assertFalse(res.selected_block_closed)
        self.assertIn("public class Pidigits", res.code)

    def test_handles_tilde_fence(self):
        resp = "~~~java\npublic class Main { public static void main(String[] a) {} }\n~~~"
        res = ec.extract_code(resp, "java")
        self.assertEqual(res.status, "ok")
        self.assertIn("public class Main", res.code)

    def test_accepts_raw_code_without_fences(self):
        resp = (
            "import sys\n"
            "n = int(sys.argv[1])\n"
            "for i in range(n):\n"
            "    print(i)\n"
        )
        res = ec.extract_code(resp, "python")
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.method, "raw_code")
        self.assertIn("import sys", res.code)

    def test_rejects_markdown_prose_only(self):
        # Caso real observado em stable-code-3b e codegemma-7b
        prose = (
            "**Chain-of-Thought Reasoning**\n\n"
            "1. **Understanding the Problem**: Read `N` from argv.\n"
            "2. **Parameter Calculation**: Determine `min_depth` and `max_depth`.\n"
            "3. **Output Formatting**: Match `diff output.txt reference.txt`.\n"
        )
        for lang in ("cpp", "java", "python"):
            res = ec.extract_code(prose, lang)
            self.assertEqual(res.status, "no_code_found", f"Falhou para {lang}")
            self.assertEqual(res.method, "none")

    def test_cli_process_response_saves_raw_and_meta(self):
        api_payload = json.dumps({
            "model": "codegemma-7b-temp0",
            "response": "Explanation...\n```python\nimport sys\nprint(sys.argv[1])\n```\n",
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 120,
            "eval_count": 30,
            "total_duration": 123456789,
        })
        with tempfile.TemporaryDirectory() as tmp:
            code_out = os.path.join(tmp, "pidigits.py")
            raw_out = os.path.join(tmp, "pidigits.raw.txt")
            meta_out = os.path.join(tmp, "pidigits.meta.json")
            with patch("sys.stdin", io.StringIO(api_payload)):
                rc = ec.main([
                    "process-response",
                    "--lang", "python",
                    "--code-out", code_out,
                    "--raw-out", raw_out,
                    "--meta-out", meta_out,
                ])
            self.assertEqual(rc, 0)
            with open(code_out, encoding="utf-8") as f:
                self.assertEqual(f.read().strip(), "import sys\nprint(sys.argv[1])")
            with open(raw_out, encoding="utf-8") as f:
                self.assertIn("Explanation...", f.read())
            with open(meta_out, encoding="utf-8") as f:
                meta = json.load(f)
            self.assertEqual(meta["extraction_status"], "ok")
            self.assertEqual(meta["extraction_method"], "fenced_lang_match")
            self.assertEqual(meta["eval_count"], 30)

    def test_cli_process_response_no_code_writes_explicit_marker(self):
        api_payload = json.dumps({
            "model": "stable-code-3b-temp0",
            "response": "This Python solution adheres precisely to the requirements.",
            "done": True,
            "done_reason": "stop",
        })
        with tempfile.TemporaryDirectory() as tmp:
            code_out = os.path.join(tmp, "pidigits.py")
            raw_out = os.path.join(tmp, "pidigits.raw.txt")
            meta_out = os.path.join(tmp, "pidigits.meta.json")
            with patch("sys.stdin", io.StringIO(api_payload)):
                rc = ec.main([
                    "process-response",
                    "--lang", "python",
                    "--code-out", code_out,
                    "--raw-out", raw_out,
                    "--meta-out", meta_out,
                ])
            self.assertEqual(rc, 0)
            with open(code_out, encoding="utf-8") as f:
                written = f.read()
            self.assertIn("EXTRACTION_FAILED:", written)
            # Garante que nao gera falso positivo sintatico no py_compile
            with self.assertRaises(SyntaxError):
                compile(written, code_out, "exec")
            with open(meta_out, encoding="utf-8") as f:
                meta = json.load(f)
            self.assertEqual(meta["extraction_status"], "no_code_found")


if __name__ == "__main__":
    unittest.main()
