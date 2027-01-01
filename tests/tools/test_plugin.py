"""The plugin registers every skill directory, and only those, by the name and description its SKILL.md front matter
gives."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_the_plugin_registers_every_skill_by_its_name():
    (plugin,) = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text())["plugins"]
    assert plugin["source"] == "./"
    for rel in plugin["skills"]:
        front = (ROOT / rel / "SKILL.md").read_text().split("---\n")[1]
        assert re.search(r"^name: [a-z-]+$", front, re.M) and re.search(r"^description: \".+\"$", front, re.M), rel
    assert sorted(plugin["skills"]) == sorted(f"./{p.parent.relative_to(ROOT)}" for p in ROOT.glob("skills/*/SKILL.md"))


def test_every_description_fits_the_500_characters_dsh_shows():
    for p in ROOT.glob("skills/*/SKILL.md"):
        description = re.search(r'^description: "(.+)"$', p.read_text(encoding="utf-8"), re.M).group(1)
        assert len(description) <= 500, f"{p.parent.name}: {len(description)}"
