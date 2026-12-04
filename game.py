import random
from copy import deepcopy

BOARD_SIZE = 4
TARGET_TILE = 2048


class Game2048:
    """A standalone implementation of 2048 with an encoded neural-network state."""

    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        self.last_animations = []
        self.best_score = 0
        self.reset()

    def reset(self):
        self.board = [[0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
        self.score = 0
        self.moves = 0
        self.best_tile = 0
        self.done = False
        self.state_before_move = None
        self.last_animations = []
        self.add_random_tile()
        self.add_random_tile()
        self.update_best_tile()

    def update_best_tile(self):
        self.best_tile = max(max(row) for row in self.board)

    def add_random_tile(self):
        empty = [(r, c) for r in range(BOARD_SIZE) for c in range(BOARD_SIZE)
                 if self.board[r][c] == 0]
        if not empty:
            return False
        r, c = self.rng.choice(empty)
        self.board[r][c] = 2 if self.rng.random() < 0.9 else 4
        return True

    def state(self):
        """Log2 encoding makes the 16 board positions suitable for a small neural network."""
        encoded = []
        for row in self.board:
            for value in row:
                encoded.append(value.bit_length() if value else 0)
        return encoded

    @property
    def state_size(self):
        return BOARD_SIZE * BOARD_SIZE

    def collapse_line(self, line):
        values = [value for value in line if value != 0]
        merged = []
        gained = 0
        i = 0
        while i < len(values):
            if i + 1 < len(values) and values[i] == values[i + 1]:
                combined = values[i] * 2
                merged.append(combined)
                gained += combined
                i += 2
            else:
                merged.append(values[i])
                i += 1
        return merged + [0] * (BOARD_SIZE - len(merged)), gained

    @staticmethod
    def _tile_animation_paths(board, action):
        """Map each tile's source and destination, including both tiles in a merge."""
        paths = []
        for line_index in range(BOARD_SIZE):
            if action in (0, 1):
                coords = [(line_index, c) for c in range(BOARD_SIZE)]
            else:
                coords = [(r, line_index) for r in range(BOARD_SIZE)]
            if action in (1, 3):
                coords.reverse()

            tiles = [(board[r][c], (r, c)) for r, c in coords if board[r][c]]
            groups = []
            i = 0
            while i < len(tiles):
                value, origin = tiles[i]
                origins = [origin]
                if i + 1 < len(tiles) and tiles[i + 1][0] == value:
                    origins.append(tiles[i + 1][1])
                    value *= 2
                    i += 1
                groups.append((value, origins))
                i += 1

            for slot, (value, origins) in enumerate(groups):
                destination = coords[slot]
                for origin in origins:
                    paths.append((board[origin[0]][origin[1]], origin, destination))
        return paths

    def move(self, action):
        """0=left, 1=right, 2=up, 3=down."""
        self.state_before_move = self.state()
        original = deepcopy(self.board)
        self.last_animations = []
        gained = 0

        if action in (0, 1):
            for r in range(BOARD_SIZE):
                line = self.board[r][:]
                if action == 1:
                    line.reverse()
                line, line_score = self.collapse_line(line)
                if action == 1:
                    line.reverse()
                self.board[r] = line
                gained += line_score
        else:
            for c in range(BOARD_SIZE):
                line = [self.board[r][c] for r in range(BOARD_SIZE)]
                if action == 3:
                    line.reverse()
                line, line_score = self.collapse_line(line)
                if action == 3:
                    line.reverse()
                for r in range(BOARD_SIZE):
                    self.board[r][c] = line[r]
                gained += line_score

        if self.board != original:
            self.last_animations = self._tile_animation_paths(original, action)
            self.score += gained
            self.moves += 1
            self.best_score = max(self.best_score, self.score)
            self.add_random_tile()
            moved = True
        else:
            moved = False

        self.update_best_tile()
        self.done = not self.has_moves()
        return moved

    def has_moves(self):
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                value = self.board[r][c]
                if value == 0:
                    return True
                if c + 1 < BOARD_SIZE and value == self.board[r][c + 1]:
                    return True
                if r + 1 < BOARD_SIZE and value == self.board[r + 1][c]:
                    return True
        return False

    def copy(self):
        clone = Game2048()
        clone.board = deepcopy(self.board)
        clone.score = self.score
        clone.moves = self.moves
        clone.best_score = self.best_score
        clone.best_tile = self.best_tile
        clone.done = self.done
        return clone
