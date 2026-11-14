import tempfile
import unittest
from pathlib import Path

from src.room_input import RoomInputError, load_dxf


ROOT = Path(__file__).resolve().parents[1]


def _dxf_text(walls, units=6):
    lines = [
        "0", "SECTION", "2", "HEADER",
        "9", "$INSUNITS", "70", str(units),
        "0", "ENDSEC",
        "0", "SECTION", "2", "ENTITIES",
    ]
    for start, end in walls:
        lines.extend(
            [
                "0", "LINE", "8", "WALLS",
                "10", str(start[0]), "20", str(start[1]), "30", "0",
                "11", str(end[0]), "21", str(end[1]), "31", "0",
            ]
        )
    lines.extend(["0", "ENDSEC", "0", "EOF"])
    return "\n".join(lines) + "\n"


class LoadDxfTests(unittest.TestCase):
    def test_loads_example_as_four_walls_in_metres(self):
        plan = load_dxf(ROOT / "files" / "sala_simples.dxf")

        self.assertEqual(len(plan.walls), 4)
        self.assertEqual(plan.bounds, (0.0, 0.0, 4.0, 3.0))
        self.assertEqual(plan.area_m2, 12.0)
        self.assertEqual(plan.walls[-1].end, plan.walls[0].start)

    def test_orders_reversed_lines_and_converts_millimetres(self):
        walls = [
            ((4000, 3000), (4000, 0)),
            ((0, 0), (0, 3000)),
            ((4000, 0), (0, 0)),
            ((0, 3000), (4000, 3000)),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "room.dxf"
            path.write_text(_dxf_text(walls, units=4), encoding="ascii")
            plan = load_dxf(path)

        self.assertEqual(plan.bounds, (0.0, 0.0, 4.0, 3.0))
        self.assertEqual(plan.area_m2, 12.0)
        for wall, next_wall in zip(plan.walls, plan.walls[1:] + plan.walls[:1]):
            self.assertEqual(wall.end, next_wall.start)

    def test_rejects_an_open_outline(self):
        walls = [
            ((0, 0), (4, 0)),
            ((4, 0), (4, 3)),
            ((4, 3), (0, 3)),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "open-room.dxf"
            path.write_text(_dxf_text(walls), encoding="ascii")

            with self.assertRaisesRegex(RoomInputError, "closed outline"):
                load_dxf(path)

    def test_rejects_unsupported_entities_on_wall_layer(self):
        text = _dxf_text([((0, 0), (4, 0))]).replace(
            "0\nLINE\n8\nWALLS", "0\nLWPOLYLINE\n8\nWALLS", 1
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unsupported-room.dxf"
            path.write_text(text, encoding="ascii")

            with self.assertRaisesRegex(RoomInputError, "only LINE entities"):
                load_dxf(path)


if __name__ == "__main__":
    unittest.main()
