import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parent.parent
SPEC = json.loads((ROOT / "openapi.json").read_text(encoding="utf-8"))


def routes_in(source):
    return set(re.findall(r'"(/api/[a-z]+)"', source))


class OpenApiTests(unittest.TestCase):
    def test_every_route_the_local_server_handles_is_documented(self):
        code = routes_in((ROOT / "app.py").read_text(encoding="utf-8"))
        self.assertEqual(code, set(SPEC["paths"]))

    def test_every_documented_route_is_routed_on_vercel(self):
        rewrites = {r["source"] for r in json.loads((ROOT / "vercel.json").read_text(encoding="utf-8"))["rewrites"]}
        self.assertEqual(rewrites, set(SPEC["paths"]))

    def test_schema_references_resolve(self):
        text = json.dumps(SPEC)
        for name in re.findall(r"#/components/schemas/(\w+)", text):
            self.assertIn(name, SPEC["components"]["schemas"])

    def test_check_in_limits_match_the_code(self):
        props = SPEC["components"]["schemas"]["CheckIn"]["properties"]
        self.assertEqual(props["journal_text"]["maxLength"], 5000)
        self.assertEqual((props["sleep_hours"]["minimum"], props["sleep_hours"]["maximum"]), (0, 24))
        self.assertEqual((props["energy_level"]["minimum"], props["energy_level"]["maximum"]), (1, 5))

    def test_batch_limit_matches_the_model(self):
        from emotion_model import EmotionModel
        from trends import MAX_ENTRIES

        batch = SPEC["paths"]["/api/batch"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        self.assertEqual(batch["properties"]["entries"]["maxItems"], EmotionModel.MAX_BATCH)
        trends = SPEC["paths"]["/api/trends"]["post"]["requestBody"]["content"]["application/json"]["schema"]
        self.assertEqual(trends["properties"]["entries"]["maxItems"], MAX_ENTRIES)


if __name__ == "__main__":
    unittest.main()
