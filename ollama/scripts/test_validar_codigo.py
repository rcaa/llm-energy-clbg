#!/usr/bin/env python3
"""Testes unitários e de integração para scripts/validar_codigo.py."""
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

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


if __name__ == "__main__":
    unittest.main()
