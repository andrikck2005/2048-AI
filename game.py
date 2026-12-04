import random
from copy import deepcopy

BOARD_SIZE = 4
TARGET_TILE = 2048


class Game2048:
    """A standalone implementation of 2048 with an encoded neural-network state."""

    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        self.reset()

    def reset(self):
        self.board = [[0] * BOARD_SIZE for _ in range(BOARD_SIZE)]
        self.score = 0
        self.best_tile = 0
        self.done = False
        self.state_before_move = None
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

    def move(self, action):
        """0=left, 1=right, 2=up, 3=down."""
        self.state_before_move = self.state()
        original = deepcopy(self.board)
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
            self.score += gained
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
        clone.best_tile = self.best_tile
        clone.done = self.done
        return clone
