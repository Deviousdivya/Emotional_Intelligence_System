import contextlib
import io
import json
import unittest

import cli


def run(argv, stdin=None):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(argv, stdin=io.StringIO(stdin) if stdin is not None else None)
    return code, out.getvalue(), err.getvalue()


class CliTests(unittest.TestCase):
    def test_prints_json_for_a_check_in(self):
        code, out, _ = run(["I feel calm and rested", "--sleep", "8"])
        self.assertEqual(code, 0)
        self.assertIn("predicted_state", json.loads(out))

    def test_explain_adds_supporting_words(self):
        code, out, _ = run(["so much to do and no time", "--explain"])
        self.assertEqual(code, 0)
        self.assertIn("supporting_words", json.loads(out))

    def test_reads_stdin_with_a_dash(self):
        code, out, _ = run(["-"], stdin="a quiet, steady morning")
        self.assertEqual(code, 0)
        self.assertIn("what_to_do", json.loads(out))

    def test_empty_text_is_an_error_not_a_crash(self):
        code, out, err = run(["   "])
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("error:", err)


if __name__ == "__main__":
    unittest.main()
