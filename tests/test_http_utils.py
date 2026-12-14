import unittest

from http_utils import cors_headers, request_id


class RequestIdTests(unittest.TestCase):
    def test_keeps_a_well_formed_id(self):
        self.assertEqual(request_id("trace-abc-12345"), "trace-abc-12345")

    def test_replaces_missing_or_malformed_ids(self):
        for bad in (None, "", "short", "has spaces in it!", "x" * 65, "<script>alert(1)</script>"):
            new = request_id(bad)
            self.assertRegex(new, r"^[0-9a-f]{32}$")

    def test_generated_ids_are_unique(self):
        self.assertNotEqual(request_id(), request_id())


class CorsTests(unittest.TestCase):
    def test_off_by_default(self):
        self.assertEqual(cors_headers("https://a.example", ""), {})
        self.assertEqual(cors_headers("https://a.example", None), {})

    def test_wildcard(self):
        self.assertEqual(cors_headers("https://a.example", "*"), {"Access-Control-Allow-Origin": "*"})

    def test_allow_list_echoes_only_listed_origins(self):
        allowed = "https://a.example, https://b.example"
        self.assertEqual(cors_headers("https://b.example", allowed)["Access-Control-Allow-Origin"], "https://b.example")
        self.assertEqual(cors_headers("https://evil.example", allowed), {})
        self.assertEqual(cors_headers(None, allowed), {})


if __name__ == "__main__":
    unittest.main()
