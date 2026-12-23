#!/usr/bin/env python3
"""Testes unitários e de integração para scripts/validar_codigo.py."""
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

import gerar_referencias_clbg as grc
import validar_codigo as vc


class TestCppCommandBuilding(unittest.TestCase):
    def test_base_clbg_flags(self):
        cmd = vc.build_cpp_compile_command("prog.cpp", "prog", problema="fasta", codigo="int main(){}")
        self.assertEqual(cmd[0], "g++")
        self.assertIn("-O2", cmd)
        self.assertIn("-std=c++17", cmd)
        self.assertIn("-pthread", cmd)
        self.assertIn("-lm", cmd)
        self.assertNotIn("-lgmp", cmd)
        self.assertNotIn("-fopenmp", cmd)

    def test_pidigits_adds_gmp_link_flags(self):
        cmd = vc.build_cpp_compile_command("pidigits.cpp", "prog", problema="pidigits", codigo="int main(){}")
        self.assertIn("-lgmpxx", cmd)
        self.assertIn("-lgmp", cmd)
        # Ordem correta para linker GNU: -lgmpxx antes de -lgmp e ambos após o fonte
        self.assertGreater(cmd.index("-lgmpxx"), cmd.index("pidigits.cpp"))
        self.assertLess(cmd.index("-lgmpxx"), cmd.index("-lgmp"))

    def test_detects_gmp_and_openmp_from_source(self):
        src = "#include <gmpxx.h>\n#include <omp.h>\nint main(){}\n"
        cmd = vc.build_cpp_compile_command("x.cpp", "prog", problema="mandelbrot", codigo=src)
        self.assertIn("-lgmpxx", cmd)
        self.assertIn("-lgmp", cmd)
        self.assertIn("-fopenmp", cmd)
        self.assertEqual(cmd.count("-lgmp"), 1)

    def test_formats_missing_gmp_error_distinctly(self):
        msg = vc._format_cpp_compile_error(
            "pidigits.cpp:2:10: fatal error: gmpxx.h: No such file or directory"
        )
        self.assertIn("dependencia de ambiente ausente (GMP", msg)
        msg_pt = vc._format_cpp_compile_error(
            "pidigits.cpp:2:10: fatal error: gmpxx.h: Arquivo ou diretório inexistente"
        )
        self.assertIn("dependencia de ambiente ausente (GMP", msg_pt)


class TestJavaClassExtraction(unittest.TestCase):
    def test_public_class(self):
        self.assertEqual(vc.extract_java_main_class("public class Mandelbrot {}"), ("Mandelbrot", True))

    def test_public_final_class_clbg_style(self):
        code = "final class Body {}\npublic final class nbody {\n  public static void main(String[] args) {}\n}\n"
        self.assertEqual(vc.extract_java_main_class(code), ("nbody", True))

    def test_package_private_final_class_clbg_style(self):
        code = "class Helper {}\nfinal class fasta {\n  public static void main(String[] args) {}\n}\n"
        self.assertEqual(vc.extract_java_main_class(code), ("fasta", False))

    def test_ignores_comments_and_strings(self):
        code = (
            "// public class FakeLine\n"
            "/* public class FakeBlock */\n"
            'class RealApp {\n'
            '  String s = "public class FakeString";\n'
            '  public static void main(String[] args) {}\n'
            '}\n'
        )
        self.assertEqual(vc.extract_java_main_class(code), ("RealApp", False))

    def test_returns_none_for_prose(self):
        self.assertEqual(vc.extract_java_main_class("To generate Mandelbrot, read N."), (None, False))


class TestComparisonHelpers(unittest.TestCase):
    def test_compara_diff_and_cmp_with_python_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = os.path.join(tmp, "a.txt")
            b = os.path.join(tmp, "b.txt")
            c = os.path.join(tmp, "c.bin")
            with open(a, "wb") as f:
                f.write(b"line1\r\nline2\r\n")
            with open(b, "wb") as f:
                f.write(b"line1\nline2\n")
            with open(c, "wb") as f:
                f.write(b"\x00\x01\x02")

            with patch("shutil.which", return_value=None):
                ok_diff, _ = vc.compara(a, b, "diff")
                self.assertTrue(ok_diff)
                ok_cmp_same, _ = vc.compara(c, c, "cmp")
                self.assertTrue(ok_cmp_same)
                ok_cmp_diff, _ = vc.compara(a, b, "cmp")
                self.assertFalse(ok_cmp_diff)


class TestRealToolchainValidation(unittest.TestCase):
    def test_valida_python_against_real_pidigits(self):
        real_src = os.path.join(
            vc.BASE_DIR, "codigo-final", "pidigits", "codegemma-7b", "cot", "temp_0", "pidigits.py"
        )
        ref = os.path.join(vc.REF_DIR, "pidigits-output.txt")
        if not (os.path.isfile(real_src) and os.path.isfile(ref)):
            self.skipTest("Artefatos reais de pidigits não disponíveis")

        with tempfile.TemporaryDirectory() as tmp:
            compilou, executou, diff_ok, motivo = vc.valida_python(
                real_src, "30", ref, "diff", tmp, problema="pidigits"
            )
        self.assertEqual(compilou, "sim(sintaxe)")
        self.assertEqual(executou, "sim")
        self.assertEqual(diff_ok, "sim", f"motivo: {motivo}")

    @unittest.skipUnless(shutil.which("g++"), "g++ não disponível no ambiente")
    def test_valida_cpp_with_cpp17_and_threads(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "sample.cpp")
            ref = os.path.join(tmp, "ref.txt")
            with open(src, "w", encoding="utf-8") as f:
                f.write(
                    "#include <cmath>\n"
                    "#include <cstdlib>\n"
                    "#include <iostream>\n"
                    "#include <thread>\n"
                    "int main(int argc, char** argv) {\n"
                    "  int n = std::atoi(argv[1]);\n"
                    "  int result = 0;\n"
                    "  std::thread t([&](){ result = static_cast<int>(std::sqrt(n * n)); });\n"
                    "  t.join();\n"
                    "  auto [a, b] = std::pair{result, result + 1};\n"
                    '  std::cout << a << " " << b << "\\n";\n'
                    "  return 0;\n"
                    "}\n"
                )
            with open(ref, "wb") as f:
                f.write(b"10 11\n")

            compilou, executou, diff_ok, motivo = vc.valida_cpp(
                src, "10", ref, "diff", tmp, problema="binary-trees"
            )
            self.assertEqual((compilou, executou, diff_ok), ("sim", "sim", "sim"), motivo)

    @unittest.skipUnless(shutil.which("g++"), "g++ não disponível no ambiente")
    def test_valida_cpp_gmp_compiles_or_reports_missing_env_dep(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "pidigits.cpp")
            ref = os.path.join(tmp, "ref.txt")
            with open(src, "w", encoding="utf-8") as f:
                f.write(
                    "#include <gmpxx.h>\n"
                    "#include <iostream>\n"
                    "int main(int argc, char** argv) {\n"
                    "  mpz_class x(argv[1]);\n"
                    '  std::cout << (x * 2) << "\\n";\n'
                    "  return 0;\n"
                    "}\n"
                )
            with open(ref, "wb") as f:
                f.write(b"60\n")

            compilou, executou, diff_ok, motivo = vc.valida_cpp(
                src, "30", ref, "diff", tmp, problema="pidigits"
            )
            if vc.check_gmp_available():
                self.assertEqual((compilou, executou, diff_ok), ("sim", "sim", "sim"), motivo)
            else:
                self.assertEqual(compilou, "nao")
                self.assertIn("dependencia de ambiente ausente (GMP", motivo)

    @unittest.skipUnless(
        shutil.which("javac") and shutil.which("java"),
        "JDK (javac/java) não disponível no ambiente",
    )
    def test_valida_java_package_private_and_public_final_with_utf8(self):
        cases = [
            (
                "public final class PiApp {\n"
                "  // Calcula dígitos de π\n"
                "  public static void main(String[] args) {\n"
                "    System.out.println(args[0]);\n"
                "  }\n"
                "}\n"
            ),
            (
                "class Helper {}\n"
                "final class fasta {\n"
                "  public static void main(String[] args) {\n"
                "    System.out.println(args[0]);\n"
                "  }\n"
                "}\n"
            ),
        ]
        for idx, code in enumerate(cases):
            with tempfile.TemporaryDirectory() as tmp:
                src = os.path.join(tmp, f"case{idx}.java")
                ref = os.path.join(tmp, "ref.txt")
                with open(src, "w", encoding="utf-8") as f:
                    f.write(code)
                with open(ref, "wb") as f:
                    f.write(b"30\n")

                compilou, executou, diff_ok, motivo = vc.valida_java(
                    src, "30", ref, "diff", tmp, problema="fasta"
                )
                self.assertEqual((compilou, executou, diff_ok), ("sim", "sim", "sim"), motivo)


class TestMultiCaseEdgeValidation(unittest.TestCase):
    def test_oracles_match_canonical_and_edge_reference_files(self):
        self.assertEqual(grc.generate_or_verify(verify_only=True), 0)

    def test_obter_casos_suites(self):
        for problema in ("binary-trees", "mandelbrot", "pidigits", "fasta"):
            canonical = vc.obter_casos(problema, suite="canonical")
            all_cases = vc.obter_casos(problema, suite="all")
            self.assertEqual(len(canonical), 1)
            self.assertEqual(len(all_cases), 3)
            self.assertTrue(all_cases[0].canonical)
            self.assertFalse(all_cases[1].canonical)

    def test_model_pairing_and_qwen25_coder_3b_modelfiles(self):
        self.assertEqual(vc.PAREADO.get("qwen2.5-coder-3b"), "gemma3-4b")
        self.assertNotIn("stable-code-3b", vc.PAREADO)
        mf_dir = os.path.join(vc.BASE_DIR, "modelfiles", "gera-codigo-final", "qwen2.5-coder-3b")
        for fname, expected_temp in (("Modelfile-temp0", "0"), ("Modelfile-temp07", "0.7")):
            path = os.path.join(mf_dir, fname)
            self.assertTrue(os.path.isfile(path), f"Modelfile ausente: {path}")
            with open(path, encoding="utf-8") as f:
                content = f.read()
            self.assertIn("FROM qwen2.5-coder:3b", content)
            self.assertIn(f"PARAMETER temperature {expected_temp}", content)
            self.assertIn("PARAMETER num_predict 8192", content)
            self.assertIn("PARAMETER num_ctx 16384", content)

    def test_pidigits_edge_case_catches_real_codegemma_padding_bug(self):
        slm_src = os.path.join(
            vc.BASE_DIR,
            "codigo-final",
            "pidigits",
            "codegemma-7b",
            "cot",
            "temp_0",
            "pidigits.py",
        )
        if not os.path.isfile(slm_src):
            self.skipTest("Artefato real de pidigits não disponível")

        spec_compliant = (
            "import sys\n"
            "n = int(sys.argv[1])\n"
            "q, r, t, k = 1, 0, 1, 0\n"
            "i = 0\n"
            "buf = []\n"
            "while i < n:\n"
            "    k += 1; k2 = 2 * k + 1\n"
            "    r = (r + 2 * q) * k2; t *= k2; q *= k\n"
            "    if q > r: continue\n"
            "    d = (q * 3 + r) // t\n"
            "    if d != (q * 4 + r) // t: continue\n"
            "    buf.append(str(d)); i += 1\n"
            "    if len(buf) == 10:\n"
            "        print(f\"{''.join(buf)}\\t:{i}\"); buf = []\n"
            "    q *= 10; r = (r - t * d) * 10\n"
            "if buf:\n"
            "    print(f\"{''.join(buf):<10}\\t:{i}\")\n"
        )

        casos_all = vc.obter_casos("pidigits", suite="all")
        casos_can = vc.obter_casos("pidigits", suite="canonical")

        with tempfile.TemporaryDirectory() as tmp:
            ok_src = os.path.join(tmp, "pidigits_ok.py")
            with open(ok_src, "w", encoding="utf-8") as f:
                f.write(spec_compliant)
            res_ok = vc.valida_casos("py", ok_src, casos_all, "diff", tmp, problema="pidigits")
        self.assertEqual(res_ok.diff_correto, "sim", res_ok.motivo_falha)
        self.assertEqual(res_ok.casos_aprovados_str, "3/3")
        self.assertEqual(res_ok.casos_falhos, [])

        with tempfile.TemporaryDirectory() as tmp:
            res_slm_can = vc.valida_casos("py", slm_src, casos_can, "diff", tmp, problema="pidigits")
        self.assertEqual(res_slm_can.diff_correto, "sim")
        self.assertEqual(res_slm_can.casos_aprovados_str, "1/1")

        with tempfile.TemporaryDirectory() as tmp:
            res_slm_all = vc.valida_casos("py", slm_src, casos_all, "diff", tmp, problema="pidigits")
        self.assertEqual(res_slm_all.diff_correto, "nao")
        self.assertEqual(res_slm_all.casos_aprovados_str, "2/3")
        self.assertTrue(any("N=27" in f for f in res_slm_all.casos_falhos))

    def test_binary_trees_edge_case_catches_missing_min_depth_floor(self):
        # Implementação propositalmente sem max(min_depth + 2, n): passa N=10 e N=7, falha N=4
        buggy_code = (
            "import sys\n"
            "def make_tree(d): return (make_tree(d-1), make_tree(d-1)) if d > 0 else (None, None)\n"
            "def check(node): return 1 if node[0] is None else 1 + check(node[0]) + check(node[1])\n"
            "n = int(sys.argv[1])\n"
            "min_depth = 4\n"
            "max_depth = n\n"  # BUG: deveria ser max(min_depth + 2, n)
            "stretch = max_depth + 1\n"
            "print(f'stretch tree of depth {stretch}\\t check: {check(make_tree(stretch))}')\n"
            "ll = make_tree(max_depth)\n"
            "for d in range(min_depth, max_depth + 1, 2):\n"
            "    it = 1 << (max_depth - d + min_depth)\n"
            "    c = sum(check(make_tree(d)) for _ in range(it))\n"
            "    print(f'{it}\\t trees of depth {d}\\t check: {c}')\n"
            "print(f'long lived tree of depth {max_depth}\\t check: {check(ll)}')\n"
        )
        casos = vc.obter_casos("binary-trees", suite="all")
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "binary-trees.py")
            with open(src, "w", encoding="utf-8") as f:
                f.write(buggy_code)
            res = vc.valida_casos("py", src, casos, "diff", tmp, problema="binary-trees")
        self.assertEqual(res.diff_correto, "nao")
        self.assertEqual(res.casos_aprovados_str, "2/3")
        self.assertTrue(any("N=4" in f for f in res.casos_falhos))

    def test_mandelbrot_edge_case_catches_missing_bit_padding(self):
        # Implementação que omite o último byte parcial quando N % 8 != 0: passa N=200 e N=64, falha N=13
        buggy_code = (
            "import sys\n"
            "n = int(sys.argv[1])\n"
            "out = bytearray(f'P4\\n{n} {n}\\n'.encode('ascii'))\n"
            "inv_n = 2.0 / n\n"
            "for y in range(n):\n"
            "    ci = y * inv_n - 1.0\n"
            "    acc = 0; bits = 0\n"
            "    for x in range(n):\n"
            "        cr = x * inv_n - 1.5\n"
            "        zr = zi = tr = ti = 0.0\n"
            "        for _ in range(50):\n"
            "            zi = 2.0 * zr * zi + ci; zr = tr - ti + cr\n"
            "            tr = zr * zr; ti = zi * zi\n"
            "            if tr + ti > 4.0: break\n"
            "        acc = (acc << 1) | (1 if tr + ti <= 4.0 else 0)\n"
            "        bits += 1\n"
            "        if bits == 8:\n"
            "            out.append(acc); acc = 0; bits = 0\n"
            "    # BUG: nao faz flush/padding quando bits > 0\n"
            "sys.stdout.buffer.write(out)\n"
        )
        casos = vc.obter_casos("mandelbrot", suite="all")
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "mandelbrot.py")
            with open(src, "w", encoding="utf-8") as f:
                f.write(buggy_code)
            res = vc.valida_casos("py", src, casos, "cmp", tmp, problema="mandelbrot")
        self.assertEqual(res.diff_correto, "nao")
        self.assertEqual(res.casos_aprovados_str, "2/3")
        self.assertTrue(any("N=13" in f for f in res.casos_falhos))

    def test_fasta_edge_case_catches_extra_newline_on_multiples_of_60(self):
        # Usa o oráculo oficial, mas injeta uma linha em branco extra quando n == 60
        buggy_code = (
            "import os, sys\n"
            f"sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r})\n"
            "import gerar_referencias_clbg as grc\n"
            "n = int(sys.argv[1])\n"
            "data = grc.oracle_fasta(n)\n"
            "if n % 60 == 0:\n"
            "    data += b'\\n'\n"
            "sys.stdout.buffer.write(data)\n"
        )
        casos = vc.obter_casos("fasta", suite="all")
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "fasta.py")
            with open(src, "w", encoding="utf-8") as f:
                f.write(buggy_code)
            res = vc.valida_casos("py", src, casos, "diff", tmp, problema="fasta")
        self.assertEqual(res.diff_correto, "nao")
        self.assertEqual(res.casos_aprovados_str, "2/3")
        self.assertTrue(any("N=60" in f for f in res.casos_falhos))


if __name__ == "__main__":
    unittest.main()
