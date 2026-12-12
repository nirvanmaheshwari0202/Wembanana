"""
Chessbot League 2026 entry -- a from-scratch alpha-beta searcher.

Ported from "Liszt" (a UCI C++ engine). The neural evaluation is intentionally
dropped: the rules ban pre-trained networks and external/packed data, and the
200 KB net could not live inside a 100 KB bot.py anyway. What remains is Liszt's
search -- iterative-deepening negamax with alpha-beta, a transposition table,
quiescence search, MVV-LVA / killer / history move ordering, null-move pruning,
late-move reductions and check extensions -- over the hand-written PeSTO tapered
evaluation (the engine's own fallback eval, which is just numeric tables in code
and so is allowed).

Nothing about the rules of chess is hard-coded: every move, check and terminal
test comes from python-chess, so the bot keeps working if the finals change the
rules, and it is Chess960-correct (castling is handled by the library, not us).
"""

import time
import chess

# ----------------------------------------------------------------------------
# Evaluation: PeSTO tapered piece-square tables (identical values to Liszt).
# Tables are written from White's point of view, rank 8 first (a8..h8, ..).
# ----------------------------------------------------------------------------

MG_VALUE = [82, 337, 365, 477, 1025, 0]
EG_VALUE = [94, 281, 297, 512,  936, 0]
PHASE_INC = [0, 1, 1, 2, 4, 0]
PHASE_MAX = 24

MG_PAWN = [
      0,   0,   0,   0,   0,   0,   0,   0,
     98, 134,  61,  95,  68, 126,  34, -11,
     -6,   7,  26,  31,  65,  56,  25, -20,
    -14,  13,   6,  21,  23,  12,  17, -23,
    -27,  -2,  -5,  12,  17,   6,  10, -25,
    -26,  -4,  -4, -10,   3,   3,  33, -12,
    -35,  -1, -20, -23, -15,  24,  38, -22,
      0,   0,   0,   0,   0,   0,   0,   0,
]
EG_PAWN = [
      0,   0,   0,   0,   0,   0,   0,   0,
    178, 173, 158, 134, 147, 132, 165, 187,
     94, 100,  85,  67,  56,  53,  82,  84,
     32,  24,  13,   5,  -2,   4,  17,  17,
     13,   9,  -3,  -7,  -7,  -8,   3,  -1,
      4,   7,  -6,   1,   0,  -5,  -1,  -8,
     13,   8,   8,  10,  13,   0,   2,  -7,
      0,   0,   0,   0,   0,   0,   0,   0,
]
MG_KNIGHT = [
   -167, -89, -34, -49,  61, -97, -15,-107,
    -73, -41,  72,  36,  23,  62,   7, -17,
    -47,  60,  37,  65,  84, 129,  73,  44,
     -9,  17,  19,  53,  37,  69,  18,  22,
    -13,   4,  16,  13,  28,  19,  21,  -8,
    -23,  -9,  12,  10,  19,  17,  25, -16,
    -29, -53, -12,  -3,  -1,  18, -14, -19,
   -105, -21, -58, -33, -17, -28, -19, -23,
]
EG_KNIGHT = [
    -58, -38, -13, -28, -31, -27, -63, -99,
    -25,  -8, -25,  -2,  -9, -25, -24, -52,
    -24, -20,  10,   9,  -1,  -9, -19, -41,
    -17,   3,  22,  22,  22,  11,   8, -18,
    -18,  -6,  16,  25,  16,  17,   4, -18,
    -23,  -3,  -1,  15,  10,  -3, -20, -22,
    -42, -20, -10,  -5,  -2, -20, -23, -44,
    -29, -51, -23, -15, -22, -18, -50, -64,
]
MG_BISHOP = [
    -29,   4, -82, -37, -25, -42,   7,  -8,
    -26,  16, -18, -13,  30,  59,  18, -47,
    -16,  37,  43,  40,  35,  50,  37,  -2,
     -4,   5,  19,  50,  37,  37,   7,  -2,
     -6,  13,  13,  26,  34,  12,  10,   4,
      0,  15,  15,  15,  14,  27,  18,  10,
      4,  15,  16,   0,   7,  21,  33,   1,
    -33,  -3, -14, -21, -13, -12, -39, -21,
]
EG_BISHOP = [
    -14, -21, -11,  -8,  -7,  -9, -17, -24,
     -8,  -4,   7, -12,  -3, -13,  -4, -14,
      2,  -8,   0,  -1,  -2,   6,   0,   4,
     -3,   9,  12,   9,  14,  10,   3,   2,
     -6,   3,  13,  19,   7,  10,  -3,  -9,
    -12,  -3,   8,  10,  13,   3,  -7, -15,
    -14, -18,  -7,  -1,   4,  -9, -15, -27,
    -23,  -9, -23,  -5,  -9, -16,  -5, -17,
]
MG_ROOK = [
     32,  42,  32,  51,  63,   9,  31,  43,
     27,  32,  58,  62,  80,  67,  26,  44,
     -5,  19,  26,  36,  17,  45,  61,  16,
    -24, -11,   7,  26,  24,  35,  -8, -20,
    -36, -26, -12,  -1,   9,  -7,   6, -23,
    -45, -25, -16, -17,   3,   0,  -5, -33,
    -44, -16, -20,  -9,  -1,  11,  -6, -71,
    -19, -13,   1,  17,  16,   7, -37, -26,
]
EG_ROOK = [
     13,  10,  18,  15,  12,  12,   8,   5,
     11,  13,  13,  11,  -3,   3,   8,   3,
      7,   7,   7,   5,   4,  -3,  -5,  -3,
      4,   3,  13,   1,   2,   1,  -1,   2,
      3,   5,   8,   4,  -5,  -6,  -8, -11,
     -4,   0,  -5,  -1,  -7, -12,  -8, -16,
     -6,  -6,   0,   2,  -9,  -9, -11,  -3,
     -9,   2,   3,  -1,  -5, -13,   4, -20,
]
MG_QUEEN = [
    -28,   0,  29,  12,  59,  44,  43,  45,
    -24, -39,  -5,   1, -16,  57,  28,  54,
    -13, -17,   7,   8,  29,  56,  47,  57,
    -27, -27, -16, -16,  -1,  17,  -2,   1,
     -9, -26,  -9, -10,  -2,  -4,   3,  -3,
    -14,   2, -11,  -2,  -5,   2,  14,   5,
    -35,  -8,  11,   2,   8,  15,  -3,   1,
     -1, -18,  -9,  10, -15, -25, -31, -50,
]
EG_QUEEN = [
     -9,  22,  22,  27,  27,  19,  10,  20,
    -17,  20,  32,  41,  58,  25,  30,   0,
    -20,   6,   9,  49,  47,  35,  19,   9,
      3,  22,  24,  45,  57,  40,  57,  36,
    -18,  28,  19,  47,  31,  34,  39,  23,
    -16, -27,  15,   6,   9,  17,  10,   5,
    -22, -23, -30, -16, -16, -23, -36, -32,
    -33, -28, -22, -43,  -5, -32, -20, -41,
]
MG_KING = [
    -65,  23,  16, -15, -56, -34,   2,  13,
     29,  -1, -20,  -7,  -8,  -4, -38, -29,
     -9,  24,   2, -16, -20,   6,  22, -22,
    -17, -20, -12, -27, -30, -25, -14, -36,
    -49,  -1, -27, -39, -46, -44, -33, -51,
    -14, -14, -22, -46, -44, -30, -15, -27,
      1,   7,  -8, -64, -43, -16,   9,   8,
    -15,  36,  12, -54,   8, -28,  24,  14,
]
EG_KING = [
    -74, -35, -18, -18, -11,  15,   4, -17,
    -12,  17,  14,  17,  17,  38,  23,  11,
     10,  17,  23,  15,  20,  45,  44,  13,
     -8,  22,  24,  27,  26,  33,  26,   3,
    -18,  -4,  21,  24,  27,  23,   9, -11,
    -19,  -3,  11,  21,  23,  16,   7,  -9,
    -27, -11,   4,  13,  14,   4,  -5, -17,
    -53, -34, -21, -11, -28, -14, -24, -43,
]

_MG_PST = [MG_PAWN, MG_KNIGHT, MG_BISHOP, MG_ROOK, MG_QUEEN, MG_KING]
_EG_PST = [EG_PAWN, EG_KNIGHT, EG_BISHOP, EG_ROOK, EG_QUEEN, EG_KING]

# Flatten to per-(color, piece_type, square) lookups indexed 0..63 by the
# python-chess square number (a1 = 0 .. h8 = 63). The PeSTO tables above are
# laid out a8..h8 first, so White reads them with sq ^ 56 and Black reads them
# straight, matching Liszt's `idx = (c==0)?(sq^56):sq`.
# piece_type in python-chess is 1..6 (PAWN..KING); we index with pt-1.
MG = [[[0] * 64 for _ in range(7)] for _ in range(2)]  # [color][piece_type][sq]
EG = [[[0] * 64 for _ in range(7)] for _ in range(2)]

for _pt in range(6):
    for _sq in range(64):
        w_idx = _sq ^ 56
        b_idx = _sq
        MG[chess.WHITE][_pt + 1][_sq] = MG_VALUE[_pt] + _MG_PST[_pt][w_idx]
        EG[chess.WHITE][_pt + 1][_sq] = EG_VALUE[_pt] + _EG_PST[_pt][w_idx]
        MG[chess.BLACK][_pt + 1][_sq] = MG_VALUE[_pt] + _MG_PST[_pt][b_idx]
        EG[chess.BLACK][_pt + 1][_sq] = EG_VALUE[_pt] + _EG_PST[_pt][b_idx]

_PHASE = [0] + PHASE_INC  # indexed by piece_type 1..6


def evaluate(board):
    """Tapered PeSTO evaluation from the side-to-move's point of view."""
    mg = 0
    eg = 0
    phase = 0
    pm = board.piece_map()
    for sq, piece in pm.items():
        pt = piece.piece_type
        col = piece.color
        if col:  # WHITE is True
            mg += MG[1][pt][sq]
            eg += EG[1][pt][sq]
        else:
            mg -= MG[0][pt][sq]
            eg -= EG[0][pt][sq]
        phase += _PHASE[pt]
    if phase > PHASE_MAX:
        phase = PHASE_MAX
    score = (mg * phase + eg * (PHASE_MAX - phase)) // PHASE_MAX
    return score if board.turn else -score


# ----------------------------------------------------------------------------
# Search
# ----------------------------------------------------------------------------

INF = 32000
MATE = 30000
MATE_IN_MAX = MATE - 256
MAX_PLY = 64

BOUND_EXACT = 0
BOUND_LOWER = 1
BOUND_UPPER = 2

# MVV-LVA victim*16 - attacker, both piece_type 1..6.
_MVVLVA = [[0] * 7 for _ in range(7)]
for _v in range(1, 7):
    for _a in range(1, 7):
        _MVVLVA[_v][_a] = _v * 16 - _a


class TimeUp(Exception):
    pass


class Engine:
    def __init__(self):
        self.tt = {}          # key -> (depth, score, flag, move)
        self.tt_cap = 700000  # keep well under the 256 MB cap
        self.killers = [[None, None] for _ in range(MAX_PLY)]
        self.history = {}     # (from, to) -> int
        self.nodes = 0
        self.deadline = 0.0
        self.stop = False

    def new_search(self):
        self.killers = [[None, None] for _ in range(MAX_PLY)]
        self.history = {}
        self.nodes = 0
        self.stop = False

    # -- time ----------------------------------------------------------------
    def out_of_time(self):
        if self.stop:
            return True
        # Only hit the clock every so often; perf_counter is cheap but not free.
        if (self.nodes & 255) != 0:
            return False
        if time.perf_counter() >= self.deadline:
            self.stop = True
            return True
        return False

    # -- move ordering -------------------------------------------------------
    def score_moves(self, board, moves, tt_move, ply):
        killers = self.killers[ply]
        k0, k1 = killers[0], killers[1]
        hist = self.history
        scored = []
        for m in moves:
            if m == tt_move:
                s = 1 << 20
            elif board.is_capture(m):
                if board.is_en_passant(m):
                    victim = chess.PAWN
                else:
                    victim = board.piece_type_at(m.to_square)
                attacker = board.piece_type_at(m.from_square)
                s = (1 << 16) + _MVVLVA[victim][attacker]
                if m.promotion:
                    s += 2000
            elif m.promotion:
                s = (1 << 15) + 100 + m.promotion
            elif m == k0:
                s = 1 << 15
            elif m == k1:
                s = (1 << 15) - 1
            else:
                s = hist.get((m.from_square, m.to_square), 0)
            scored.append((s, m))
        scored.sort(key=lambda t: t[0], reverse=True)
        return [m for _, m in scored]

    # -- quiescence ----------------------------------------------------------
    def quiescence(self, board, alpha, beta, ply):
        if self.out_of_time():
            raise TimeUp
        self.nodes += 1

        stand_pat = evaluate(board)
        if stand_pat >= beta:
            return stand_pat
        if stand_pat > alpha:
            alpha = stand_pat
        if ply >= MAX_PLY:
            return stand_pat

        captures = list(board.generate_legal_captures())
        if captures:
            captures = self.score_moves(board, captures, None, ply)

        best = stand_pat
        for m in captures:
            board.push(m)
            score = -self.quiescence(board, -beta, -alpha, ply + 1)
            board.pop()
            if score > best:
                best = score
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        break
        return best

    # -- negamax -------------------------------------------------------------
    def negamax(self, board, depth, alpha, beta, ply):
        if self.out_of_time():
            raise TimeUp

        is_root = (ply == 0)
        pv_node = (beta - alpha) > 1

        if not is_root:
            # Draw detection -- all via python-chess, so it is rule-agnostic.
            if board.is_repetition(2) or board.is_fifty_moves() \
                    or board.is_insufficient_material():
                return 0
            # Mate-distance pruning.
            if alpha < -MATE + ply:
                alpha = -MATE + ply
            if beta > MATE - ply - 1:
                beta = MATE - ply - 1
            if alpha >= beta:
                return alpha

        in_check = board.is_check()
        if in_check:
            depth += 1

        if depth <= 0:
            return self.quiescence(board, alpha, beta, ply)

        self.nodes += 1
        key = board._transposition_key()

        tt_move = None
        entry = self.tt.get(key)
        if entry is not None:
            e_depth, e_score, e_flag, e_move = entry
            tt_move = e_move
            if not pv_node and not is_root and e_depth >= depth:
                s = e_score
                if s > MATE_IN_MAX:
                    s -= ply
                elif s < -MATE_IN_MAX:
                    s += ply
                if e_flag == BOUND_EXACT:
                    return s
                if e_flag == BOUND_LOWER and s >= beta:
                    return s
                if e_flag == BOUND_UPPER and s <= alpha:
                    return s

        # Null-move pruning.
        if (not pv_node and not in_check and depth >= 3
                and self._has_non_pawn_material(board)):
            R = 2 + depth // 6
            board.push(chess.Move.null())
            score = -self.negamax(board, depth - 1 - R, -beta, -beta + 1, ply + 1)
            board.pop()
            if score >= beta:
                return beta

        moves = list(board.legal_moves)
        if not moves:
            return (-MATE + ply) if in_check else 0
        moves = self.score_moves(board, moves, tt_move, ply)

        best_score = -INF
        best_move = None
        orig_alpha = alpha
        move_count = 0

        for m in moves:
            move_count += 1
            is_cap = board.is_capture(m)
            board.push(m)

            if move_count == 1:
                score = -self.negamax(board, depth - 1, -beta, -alpha, ply + 1)
            else:
                reduction = 0
                if depth >= 3 and move_count > 3 and not in_check \
                        and not is_cap and not m.promotion:
                    reduction = 1 + (1 if move_count > 6 else 0)
                score = -self.negamax(board, depth - 1 - reduction,
                                      -alpha - 1, -alpha, ply + 1)
                if score > alpha and reduction > 0:
                    score = -self.negamax(board, depth - 1,
                                          -alpha - 1, -alpha, ply + 1)
                if alpha < score < beta:
                    score = -self.negamax(board, depth - 1, -beta, -alpha, ply + 1)

            board.pop()

            if score > best_score:
                best_score = score
                best_move = m
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        if not is_cap:
                            km = self.killers[ply]
                            if km[0] != m:
                                km[1] = km[0]
                                km[0] = m
                            fk = (m.from_square, m.to_square)
                            self.history[fk] = self.history.get(fk, 0) + depth * depth
                        break

        if best_score <= orig_alpha:
            flag = BOUND_UPPER
        elif best_score >= beta:
            flag = BOUND_LOWER
        else:
            flag = BOUND_EXACT

        stored = best_score
        if stored > MATE_IN_MAX:
            stored += ply
        elif stored < -MATE_IN_MAX:
            stored -= ply
        if len(self.tt) < self.tt_cap or key in self.tt:
            self.tt[key] = (depth, stored, flag, best_move)

        return best_score

    @staticmethod
    def _has_non_pawn_material(board):
        turn = board.turn
        occ = board.occupied_co[turn]
        return bool((board.knights | board.bishops | board.rooks | board.queens) & occ)

    # -- root ----------------------------------------------------------------
    def search(self, board, time_limit):
        self.new_search()
        start = time.perf_counter()
        # Stop at ~75% of the budget (the kit's advice), leaving headroom for a
        # slower arena machine and the 50 ms overhead tolerance. The hard
        # deadline aborts mid-search; the soft one decides whether to start a
        # new iteration we might not finish.
        self.deadline = start + time_limit * 0.75
        soft = start + time_limit * 0.45

        base = len(board.move_stack)
        legal = list(board.legal_moves)
        if not legal:
            return None
        best_move = legal[0]
        best_score = 0

        for depth in range(1, MAX_PLY + 1):
            try:
                score = self.negamax(board, depth, -INF, INF, 0)
            except TimeUp:
                # A timeout unwinds through pushed moves without their pops, so
                # put the board back exactly as we received it before we read
                # its key or return a move.
                while len(board.move_stack) > base:
                    board.pop()
                break

            entry = self.tt.get(board._transposition_key())
            if entry is not None and entry[3] is not None:
                best_move = entry[3]
                best_score = score

            # Stop early on a found mate or once past the soft limit.
            if abs(best_score) >= MATE_IN_MAX:
                break
            if time.perf_counter() >= soft:
                break

        return best_move


_ENGINE = Engine()
_LAST_FEN_KEY = None


def get_move(board, time_limit):
    """Entry point required by the arena."""
    global _LAST_FEN_KEY
    # Fresh transposition table at the start of each game (new process per game,
    # but guard anyway in case the same engine object sees an unrelated start).
    if board.fullmove_number <= 1 and board.turn == chess.WHITE:
        key = board._transposition_key()
        if key != _LAST_FEN_KEY:
            _ENGINE.tt.clear()
            _LAST_FEN_KEY = key

    # Capture the root legal moves BEFORE searching, so the final safety check
    # never depends on the board's state after the search (a timeout could have
    # left it unwound to a different position).
    legal = list(board.legal_moves)
    move = _ENGINE.search(board, time_limit)
    if move is None or move not in legal:
        # Never forfeit on a bad move.
        return legal[0] if legal else chess.Move.null()
    return move
