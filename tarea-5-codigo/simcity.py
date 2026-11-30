# Equipo (nombre del grupo): Innova
# Integrantes (nombre y cédula, uno por línea):
# - Jonathan Sarli 30496924
# - Diego Moreno 32226501
# - Gabriel Jiménez 3200185

# haga su tarea aqui
import json
import math
import os
import sys

ROWS = 15
COLS = 29  # A..Z (26) + AA, AB, AC (3) = 29


def col_to_index(col_str: str) -> int:
    """Convert Excel-style column string (A..AC) to 0-based index."""
    col_str = col_str.strip().upper()
    if not col_str.isalpha():
        return -1
    result = 0
    for ch in col_str:
        result = result * 26 + (ord(ch) - ord("A") + 1)
    idx = result - 1
    return idx if 0 <= idx < COLS else -1


def index_to_col(idx: int) -> str:
    """Convert 0-based column index to Excel-style column string."""
    idx += 1
    chars = []
    while idx > 0:
        idx, rem = divmod(idx - 1, 26)
        chars.append(chr(ord("A") + rem))
    return "".join(reversed(chars))


def parse_row(row_str: str) -> int:
    """Convert 1-based row string (1..15) to 0-based index."""
    row_str = row_str.strip()
    if not row_str.isdigit():
        return -1
    val = int(row_str)
    return val - 1 if 1 <= val <= ROWS else -1


def parse_cell_tokens(tokens: list[str]) -> tuple[int, int]:
    """
    Parse cell coordinate from tokens.
    Supports both separated tokens ['c', '4'] and combined ['c4'].
    Returns (row_idx, col_idx) or (-1, -1) if invalid.
    """
    if len(tokens) == 2:
        c_idx = col_to_index(tokens[0])
        r_idx = parse_row(tokens[1])
        return (r_idx, c_idx) if (r_idx != -1 and c_idx != -1) else (-1, -1)
    if len(tokens) == 1:
        tok = tokens[0].strip()
        alpha_part = ""
        digit_part = ""
        for ch in tok:
            if ch.isalpha() and not digit_part:
                alpha_part += ch
            elif ch.isdigit():
                digit_part += ch
            else:
                return (-1, -1)
        if alpha_part and digit_part:
            c_idx = col_to_index(alpha_part)
            r_idx = parse_row(digit_part)
            return (r_idx, c_idx) if (r_idx != -1 and c_idx != -1) else (-1, -1)
    return (-1, -1)


class Zone:
    """Represents a 3x3 residential, commercial, or industrial zone."""

    def __init__(
        self,
        zone_type: str,
        top_row: int,
        left_col: int,
        level: int = 0,
        decayed_last_tick: bool = False,
    ):
        self.zone_type = zone_type.lower()  # 'r', 'c', or 'i'
        self.top_row = top_row
        self.left_col = left_col
        self.level = level
        self.decayed_last_tick = decayed_last_tick

    def cells(self) -> set[tuple[int, int]]:
        """Return all 9 (row, col) coordinates occupied by this zone."""
        return {
            (r, c)
            for r in range(self.top_row, self.top_row + 3)
            for c in range(self.left_col, self.left_col + 3)
        }

    def orthogonal_neighbors(self) -> set[tuple[int, int]]:
        """Return valid grid coordinates orthogonally adjacent to this 3x3 zone."""
        neighbors = set()
        for offset in range(3):
            candidates = [
                (self.top_row - 1, self.left_col + offset),      # Top edge
                (self.top_row + 3, self.left_col + offset),      # Bottom edge
                (self.top_row + offset, self.left_col - 1),      # Left edge
                (self.top_row + offset, self.left_col + 3),      # Right edge
            ]
            for r, c in candidates:
                if 0 <= r < ROWS and 0 <= c < COLS:
                    neighbors.add((r, c))
        return neighbors

    def distance_to_zone(self, other: "Zone") -> int:
        """Minimum Manhattan distance between the edges of two 3x3 zones."""
        r1_min, r1_max = self.top_row, self.top_row + 2
        c1_min, c1_max = self.left_col, self.left_col + 2
        r2_min, r2_max = other.top_row, other.top_row + 2
        c2_min, c2_max = other.left_col, other.left_col + 2

        dr = max(0, r1_min - r2_max, r2_min - r1_max)
        dc = max(0, c1_min - c2_max, c2_min - c1_max)
        return dr + dc

    def render_row(self, rel_row: int) -> str:
        """Render one 9-character row (rel_row in 0..2) based on current level."""
        start_idx = rel_row * 9
        chars = []
        for i in range(9):
            letter_idx = start_idx + i
            ch = (
                self.zone_type.upper()
                if letter_idx < self.level
                else self.zone_type.lower()
            )
            chars.append(ch)
        return "".join(chars)

    def to_dict(self) -> dict:
        return {
            "zone_type": self.zone_type,
            "top_row": self.top_row,
            "left_col": self.left_col,
            "level": self.level,
            "decayed_last_tick": self.decayed_last_tick,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Zone":
        return cls(
            zone_type=data["zone_type"],
            top_row=data["top_row"],
            left_col=data["left_col"],
            level=data.get("level", 0),
            decayed_last_tick=data.get("decayed_last_tick", False),
        )


class RoadCell:
    """Represents a single 1x1 cell belonging to a road artery."""

    def __init__(
        self,
        orientation: str,
        traffic: int = 0,
        decayed_last_tick: bool = False,
    ):
        # orientation: 'H' (horizontal), 'V' (vertical), 'X' (intersection)
        self.orientation = orientation
        self.traffic = traffic
        self.decayed_last_tick = decayed_last_tick

    def render(self) -> str:
        """Render the 3-character representation of the road cell."""
        t = self.traffic
        if self.orientation == "X":
            if 2 <= t <= 9:
                return f":{t}:"
            return ":+:"
        if self.orientation == "H":
            if t <= 1:
                return "==="
            if t <= 9:
                return f"={t}="
            if t <= 99:
                return f"{t}="
            return "99="
        # Vertical ('V')
        if t <= 1:
            return "| |"
        if t <= 9:
            return f"|{t}|"
        return "|+|"

    def to_dict(self) -> dict:
        return {
            "orientation": self.orientation,
            "traffic": self.traffic,
            "decayed_last_tick": self.decayed_last_tick,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RoadCell":
        return cls(
            orientation=data["orientation"],
            traffic=data.get("traffic", 0),
            decayed_last_tick=data.get("decayed_last_tick", False),
        )


class CityGrid:
    """Manages zones, roads, cellular automaton rules, rendering, and I/O."""

    def __init__(self):
        self.zones: list[Zone] = []
        self.roads: dict[tuple[int, int], RoadCell] = {}

    def _occupied_by_zones(self) -> set[tuple[int, int]]:
        occupied = set()
        for zone in self.zones:
            occupied.update(zone.cells())
        return occupied

    def add_zone(self, zone_type: str, top_row: int, left_col: int) -> tuple[bool, str]:
        """Attempt to place a 3x3 zone with top-left corner at (top_row, left_col)."""
        if not (0 <= top_row <= ROWS - 3 and 0 <= left_col <= COLS - 3):
            return False, "Error: la zona se sale de los límites de la cuadrícula."

        candidate = Zone(zone_type, top_row, left_col)
        new_cells = candidate.cells()

        if new_cells & self._occupied_by_zones():
            return False, "Error: la celda está ocupada por otra zona."
        if new_cells & set(self.roads.keys()):
            return False, "Error: la celda está ocupada por una arteria vial."

        self.zones.append(candidate)
        return True, ""

    def add_road(
        self, start_row: int, start_col: int, end_token: str
    ) -> tuple[bool, str]:
        """Attempt to place a horizontal or vertical road artery."""
        end_token = end_token.strip()
        path: list[tuple[int, int]] = []
        orientation = ""

        if end_token.isalpha():
            end_col = col_to_index(end_token)
            if end_col == -1:
                return False, "Error: columna de destino inválida."
            orientation = "H"
            c_min, c_max = min(start_col, end_col), max(start_col, end_col)
            path = [(start_row, c) for c in range(c_min, c_max + 1)]
        elif end_token.isdigit():
            end_row = parse_row(end_token)
            if end_row == -1:
                return False, "Error: fila de destino inválida."
            orientation = "V"
            r_min, r_max = min(start_row, end_row), max(start_row, end_row)
            path = [(r, start_col) for r in range(r_min, r_max + 1)]
        else:
            return False, "Error: destino de arteria vial inválido."

        zone_cells = self._occupied_by_zones()
        for cell in path:
            if cell in zone_cells:
                return False, "Error: la arteria vial se solapa con una zona existente."
            if cell in self.roads:
                existing = self.roads[cell]
                # Only perpendicular crossings are permitted
                if existing.orientation == orientation or existing.orientation == "X":
                    return (
                        False,
                        "Error: la celda ya está ocupada por una arteria vial paralela o intersección.",
                    )

        for cell in path:
            if cell in self.roads:
                self.roads[cell].orientation = "X"
            else:
                self.roads[cell] = RoadCell(orientation)

        return True, ""

    def _compute_traffic(self) -> dict[tuple[int, int], int]:
        """Compute effective traffic for every road cell based on adjacent zones and roads."""
        cell_to_zone: dict[tuple[int, int], Zone] = {}
        for z in self.zones:
            for c in z.cells():
                cell_to_zone[c] = z

        base_traffic: dict[tuple[int, int], int] = {}
        for (r, c) in self.roads:
            total = 0
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if (nr, nc) in cell_to_zone:
                    z = cell_to_zone[(nr, nc)]
                    total += int(math.isqrt(z.level))
            base_traffic[(r, c)] = total

        effective_traffic: dict[tuple[int, int], int] = {}
        for (r, c), base_val in base_traffic.items():
            adj_road_sum = 0
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if (nr, nc) in base_traffic:
                    adj_road_sum += base_traffic[(nr, nc)]
            effective_traffic[(r, c)] = base_val + adj_road_sum

        return effective_traffic

    def tick(self) -> None:
        """Advance simulation by one clock tick, updating zone levels and road traffic."""
        new_levels: list[int] = []
        new_decayed: list[bool] = []

        for zone in self.zones:
            growth_votes = 0
            decay_votes = 0
            adj_cells = zone.orthogonal_neighbors()
            adj_roads = [self.roads[pos] for pos in adj_cells if pos in self.roads]

            other_zones = [z for z in self.zones if z is not zone]
            nearby_r = [
                z for z in other_zones if z.zone_type == "r" and zone.distance_to_zone(z) <= 10
            ]
            nearby_c = [
                z for z in other_zones if z.zone_type == "c" and zone.distance_to_zone(z) <= 10
            ]
            nearby_i = [
                z for z in other_zones if z.zone_type == "i" and zone.distance_to_zone(z) <= 10
            ]

            sqrt_level = math.sqrt(zone.level)

            if zone.zone_type == "r":
                # Growth rules (+1 each)
                growth_votes += len(adj_roads)
                growth_votes += sum(1 for z in nearby_i if z.level < 18)
                growth_votes += sum(1 for z in nearby_c if z.level > sqrt_level)

                # Decay rules (+2 each)
                decay_votes += 2 * sum(1 for rd in adj_roads if rd.traffic > 5)
                if len(nearby_i) > 10:
                    decay_votes += 2 * (len(nearby_i) - 10)
                decay_votes += 2 * sum(1 for z in nearby_c if z.decayed_last_tick)

            elif zone.zone_type == "c":
                # Growth rules (+1 each)
                growth_votes += sum(1 for rd in adj_roads if rd.traffic > 5)
                growth_votes += len(nearby_r)
                growth_votes += sum(1 for z in nearby_i if z.level > sqrt_level)

                # Decay rules (+2 each)
                decay_votes += 2 * sum(1 for rd in adj_roads if rd.decayed_last_tick)
                decay_votes += 2 * sum(1 for z in nearby_r if z.decayed_last_tick)
                decay_votes += 2 * sum(1 for z in nearby_i if z.decayed_last_tick)

            elif zone.zone_type == "i":
                # Growth rules (+1 each)
                growth_votes += len(adj_roads)
                growth_votes += len(nearby_r)
                growth_votes += sum(1 for z in nearby_c if z.level > sqrt_level)

                # Decay rules (+2 each)
                nearby_all = nearby_r + nearby_c + nearby_i
                decay_votes += 2 * sum(1 for z in nearby_all if z.decayed_last_tick)

            if growth_votes > decay_votes:
                updated_lvl = min(27, zone.level + 1)
                decayed = False
            elif decay_votes > growth_votes:
                updated_lvl = max(0, zone.level - 1)
                decayed = updated_lvl < zone.level
            else:
                updated_lvl = zone.level
                decayed = False

            new_levels.append(updated_lvl)
            new_decayed.append(decayed)

        # Apply synchronous zone updates
        for idx, zone in enumerate(self.zones):
            zone.level = new_levels[idx]
            zone.decayed_last_tick = new_decayed[idx]

        # Recompute road traffic after zone updates
        updated_traffic = self._compute_traffic()
        for pos, road in self.roads.items():
            new_t = updated_traffic.get(pos, 0)
            road.decayed_last_tick = new_t < road.traffic
            road.traffic = new_t

    def render(self) -> str:
        """Render the 88x16 text grid (1 header row + 15 data rows)."""
        # Header: 1 leading space + 29 columns of width 3 = 88 chars
        col_headers = "".join(f"{index_to_col(c):>3}" for c in range(COLS))
        lines = [f" {col_headers}"]

        # Build lookup for zones by (row, col)
        zone_map: dict[tuple[int, int], tuple[Zone, int, int]] = {}
        for z in self.zones:
            for dr in range(3):
                for dc in range(3):
                    zone_map[(z.top_row + dr, z.left_col + dc)] = (z, dr, dc)

        for r in range(ROWS):
            row_label = f"{r + 1:>2}"
            c = 0
            row_chunks = []
            while c < COLS:
                if (r, c) in zone_map:
                    zone, rel_r, rel_c = zone_map[(r, c)]
                    if rel_c == 0:
                        row_chunks.append(zone.render_row(rel_r))
                        c += 3
                        continue
                if (r, c) in self.roads:
                    row_chunks.append(self.roads[(r, c)].render())
                else:
                    row_chunks.append("   ")
                c += 1
            # First cell starts immediately after 2-char row label:
            # 2 chars label + (29 * 3 - 1) = 88 chars total width
            full_cells = "".join(row_chunks)
            lines.append(f"{row_label}{full_cells[1:]}")

        return "\n".join(lines)

    def save_to_file(self, filepath: str) -> tuple[bool, str]:
        """Serialize current grid state to a JSON file."""
        data = {
            "zones": [z.to_dict() for z in self.zones],
            "roads": [
                {"row": r, "col": c, **road.to_dict()}
                for (r, c), road in self.roads.items()
            ],
        }
        try:
            parent = os.path.dirname(filepath)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            return True, ""
        except OSError as exc:
            return False, f"Error: no se pudo guardar el archivo ({exc})."

    @classmethod
    def load_from_file(cls, filepath: str) -> tuple["CityGrid | None", str]:
        """Load grid state from a JSON file, validating structure and bounds."""
        if not os.path.exists(filepath):
            return None, f"Error: el archivo '{filepath}' no existe."
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            grid = cls()
            for z_data in data.get("zones", []):
                z = Zone.from_dict(z_data)
                if z.zone_type not in ("r", "c", "i"):
                    return None, "Error: tipo de zona inválido en el archivo."
                if not (0 <= z.top_row <= ROWS - 3 and 0 <= z.left_col <= COLS - 3):
                    return None, "Error: zona fuera de límites en el archivo."
                if not (0 <= z.level <= 27):
                    return None, "Error: nivel de zona inválido en el archivo."
                if z.cells() & grid._occupied_by_zones():
                    return None, "Error: zonas solapadas en el archivo."
                grid.zones.append(z)

            for r_data in data.get("roads", []):
                r_idx = int(r_data["row"])
                c_idx = int(r_data["col"])
                if not (0 <= r_idx < ROWS and 0 <= c_idx < COLS):
                    return None, "Error: arteria vial fuera de límites en el archivo."
                if (r_idx, c_idx) in grid._occupied_by_zones():
                    return None, "Error: arteria vial solapada con zona en el archivo."
                road = RoadCell.from_dict(r_data)
                if road.orientation not in ("H", "V", "X"):
                    return None, "Error: orientación de arteria inválida en el archivo."
                grid.roads[(r_idx, c_idx)] = road

            return grid, ""
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return None, f"Error: archivo inválido o corrupto ({exc})."


def process_command(line: str, grid: CityGrid) -> tuple[CityGrid, bool, bool]:
    """
    Execute a single user command.
    Returns (updated_grid, should_exit, should_print_grid).
    """
    stripped = line.strip()

    # Empty Enter -> advance 1 simulation tick
    if stripped == "":
        grid.tick()
        return grid, False, True

    parts = stripped.split()
    cmd = parts[0].lower()

    if cmd == "salir":
        if len(parts) != 1:
            print("Error: el comando 'salir' no recibe argumentos.")
            return grid, False, False
        return grid, True, False

    if cmd in ("r", "c", "i"):
        r_idx, c_idx = parse_cell_tokens(parts[1:])
        if r_idx == -1 or c_idx == -1:
            print("Error: coordenada de celda inválida.")
            return grid, False, False
        ok, err = grid.add_zone(cmd, r_idx, c_idx)
        if not ok:
            print(err)
            return grid, False, False
        return grid, False, True

    if cmd == "a":
        if len(parts) == 4:
            r_idx, c_idx = parse_cell_tokens(parts[1:3])
            end_tok = parts[3]
        elif len(parts) == 3:
            r_idx, c_idx = parse_cell_tokens([parts[1]])
            end_tok = parts[2]
        else:
            print("Error: formato inválido para arteria vial. Uso: a <celda> <fin>")
            return grid, False, False

        if r_idx == -1 or c_idx == -1:
            print("Error: celda de inicio inválida.")
            return grid, False, False
        ok, err = grid.add_road(r_idx, c_idx, end_tok)
        if not ok:
            print(err)
            return grid, False, False
        return grid, False, True

    if cmd == "guardar":
        if len(parts) < 2:
            print("Error: debe especificar la ruta del archivo a guardar.")
            return grid, False, False
        filepath = stripped[len(parts[0]):].strip()
        ok, err = grid.save_to_file(filepath)
        if not ok:
            print(err)
            return grid, False, False
        return grid, False, False

    if cmd == "cargar":
        if len(parts) < 2:
            print("Error: debe especificar la ruta del archivo a cargar.")
            return grid, False, False
        filepath = stripped[len(parts[0]):].strip()
        loaded_grid, err = CityGrid.load_from_file(filepath)
        if loaded_grid is None:
            print(err)
            return grid, False, False
        return loaded_grid, False, True

    print(f"Error: comando desconocido '{parts[0]}'.")
    return grid, False, False


def main() -> None:
    grid = CityGrid()
    print(grid.render())

    while True:
        try:
            line = input("> ")
        except EOFError:
            sys.exit(0)
        except KeyboardInterrupt:
            sys.exit(0)

        grid, should_exit, should_print = process_command(line, grid)
        if should_exit:
            sys.exit(0)
        if should_print:
            print(grid.render())


if __name__ == "__main__":
    main()
