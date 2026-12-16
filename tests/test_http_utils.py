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


from http_utils import positive_float_env


class EnvTests(unittest.TestCase):
    def test_reads_a_positive_number(self):
        self.assertEqual(positive_float_env({"T": "2.5"}, "T"), 2.5)

    def test_falls_back_for_missing_bad_or_non_positive_values(self):
        for env in ({}, {"T": "abc"}, {"T": "0"}, {"T": "-1"}, {"T": "inf"}, {"T": ""}, {"T": "nan"}):
            self.assertEqual(positive_float_env(env, "T", 1.0), 1.0, env)


from http_utils import etag_for, not_modified


class EtagTests(unittest.TestCase):
    def test_same_body_same_etag_different_body_different_etag(self):
        self.assertEqual(etag_for(b"abc"), etag_for(b"abc"))
        self.assertNotEqual(etag_for(b"abc"), etag_for(b"abd"))
        self.assertRegex(etag_for(b"abc"), r'^"[0-9a-f]{16}"$')

    def test_not_modified_matching(self):
        tag = etag_for(b"abc")
        self.assertTrue(not_modified(tag, tag))
        self.assertTrue(not_modified("W/" + tag, tag))
        self.assertTrue(not_modified('"other", ' + tag, tag))
        self.assertTrue(not_modified("*", tag))
        self.assertFalse(not_modified('"other"', tag))
        self.assertFalse(not_modified(None, tag))
        self.assertFalse(not_modified("", tag))
