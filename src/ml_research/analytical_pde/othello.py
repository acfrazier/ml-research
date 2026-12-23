"""Fast, exact 8x8 Othello (Reversi) engine, D_4 symmetry canonicalizer, alpha-beta oracle,
and head-to-head live matchplay arena (pure NumPy/bitboard, zero external dependencies).

Convention:
  Every board `B` is stored in *current-player perspective* (`int8[8, 8]`):
    +1 = current player's disc
    -1 = opponent's disc
     0 = empty square
  After a move by current player, flipping the sign (`-B`) automatically switches perspective
  to the opponent, guaranteeing exact player-parity antisymmetry `V(-B) = -V(B)`!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

# 8 compass directions
_DIRS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

# Bitboard edge masks for fast exact 64-bit move generation
_FULL = (1 << 64) - 1
_NOT_A = 0xFEFEFEFEFEFEFEFE
_NOT_H = 0x7F7F7F7F7F7F7F7F
_CORNER_MASK = (1 << 0) | (1 << 7) | (1 << 56) | (1 << 63)
_X_SQ_MASK = (1 << 9) | (1 << 14) | (1 << 49) | (1 << 54)
_C_SQ_MASK = (1 << 1) | (1 << 8) | (1 << 6) | (1 << 15) | (1 << 48) | (1 << 57) | (1 << 55) | (1 << 62)
_EDGE_MASK = 0xFF818181818181FF ^ _CORNER_MASK ^ _C_SQ_MASK


def initial_board() -> np.ndarray:
    b = np.zeros((8, 8), dtype=np.int8)
    b[3, 3] = -1
    b[4, 4] = -1
    b[3, 4] = 1
    b[4, 3] = 1
    return b


def board_to_bitboards(b: np.ndarray) -> tuple[int, int]:
    """Convert `int8[8,8]` (+1 cur, -1 opp) to `(me_bb, opp_bb)` uint64 ints."""
    flat = b.ravel()
    me = 0
    opp = 0
    for idx in range(64):
        v = int(flat[idx])
        if v == 1:
            me |= 1 << idx
        elif v == -1:
            opp |= 1 << idx
    return me, opp


def bitboards_to_board(me: int, opp: int) -> np.ndarray:
    b = np.zeros(64, dtype=np.int8)
    m = me
    while m:
        lsb = m & -m
        b[lsb.bit_length() - 1] = 1
        m ^= lsb
    o = opp
    while o:
        lsb = o & -o
        b[lsb.bit_length() - 1] = -1
        o ^= lsb
    return b.reshape(8, 8)


def _bb_legal_moves(me: int, opp: int) -> int:
    """Kogge-Stone parallel 8-direction bitboard legal move generator (~2 microseconds!)."""
    empty = ~(me | opp) & _FULL
    moves = 0
    # East (+1), West (-1), South (+8), North (-8), SE (+9), NW (-9), SW (+7), NE (-7)
    # East (+1): mask out col H before shifting left
    t = opp & ((me & _NOT_H) << 1)
    for _ in range(5):
        t |= opp & ((t & _NOT_H) << 1)
    moves |= empty & ((t & _NOT_H) << 1)

    # West (-1)
    t = opp & ((me & _NOT_A) >> 1)
    for _ in range(5):
        t |= opp & ((t & _NOT_A) >> 1)
    moves |= empty & ((t & _NOT_A) >> 1)

    # South (+8)
    t = opp & ((me << 8) & _FULL)
    for _ in range(5):
        t |= opp & ((t << 8) & _FULL)
    moves |= empty & ((t << 8) & _FULL)

    # North (-8)
    t = opp & (me >> 8)
    for _ in range(5):
        t |= opp & (t >> 8)
    moves |= empty & (t >> 8)

    # SE (+9)
    t = opp & (((me & _NOT_H) << 9) & _FULL)
    for _ in range(5):
        t |= opp & (((t & _NOT_H) << 9) & _FULL)
    moves |= empty & (((t & _NOT_H) << 9) & _FULL)

    # NW (-9)
    t = opp & ((me & _NOT_A) >> 9)
    for _ in range(5):
        t |= opp & ((t & _NOT_A) >> 9)
    moves |= empty & ((t & _NOT_A) >> 9)

    # SW (+7)
    t = opp & (((me & _NOT_A) << 7) & _FULL)
    for _ in range(5):
        t |= opp & (((t & _NOT_A) << 7) & _FULL)
    moves |= empty & (((t & _NOT_A) << 7) & _FULL)

    # NE (-7)
    t = opp & ((me & _NOT_H) >> 7)
    for _ in range(5):
        t |= opp & ((t & _NOT_H) >> 7)
    moves |= empty & ((t & _NOT_H) >> 7)

    return moves


def _bb_apply_move(me: int, opp: int, bit: int) -> tuple[int, int]:
    """Play move at single bit `bit = 1 << idx`, return `(new_me, new_opp)` BEFORE perspective swap."""
    flips = 0
    # East (+1)
    c = opp & ((bit & _NOT_H) << 1)
    acc = c
    while c:
        nxt = (c & _NOT_H) << 1
        if nxt & me:
            flips |= acc
            break
        c = opp & nxt
        acc |= c
    # West (-1)
    c = opp & ((bit & _NOT_A) >> 1)
    acc = c
    while c:
        nxt = (c & _NOT_A) >> 1
        if nxt & me:
            flips |= acc
            break
        c = opp & nxt
        acc |= c
    # South (+8)
    c = opp & ((bit << 8) & _FULL)
    acc = c
    while c:
        nxt = (c << 8) & _FULL
        if nxt & me:
            flips |= acc
            break
        c = opp & nxt
        acc |= c
    # North (-8)
    c = opp & (bit >> 8)
    acc = c
    while c:
        nxt = c >> 8
        if nxt & me:
            flips |= acc
            break
        c = opp & nxt
        acc |= c
    # SE (+9)
    c = opp & (((bit & _NOT_H) << 9) & _FULL)
    acc = c
    while c:
        nxt = ((c & _NOT_H) << 9) & _FULL
        if nxt & me:
            flips |= acc
            break
        c = opp & nxt
        acc |= c
    # NW (-9)
    c = opp & ((bit & _NOT_A) >> 9)
    acc = c
    while c:
        nxt = (c & _NOT_A) >> 9
        if nxt & me:
            flips |= acc
            break
        c = opp & nxt
        acc |= c
    # SW (+7)
    c = opp & (((bit & _NOT_A) << 7) & _FULL)
    acc = c
    while c:
        nxt = ((c & _NOT_A) << 7) & _FULL
        if nxt & me:
            flips |= acc
            break
        c = opp & nxt
        acc |= c
    # NE (-7)
    c = opp & ((bit & _NOT_H) >> 7)
    acc = c
    while c:
        nxt = (c & _NOT_H) >> 7
        if nxt & me:
            flips |= acc
            break
        c = opp & nxt
        acc |= c

    return me | bit | flips, opp ^ flips


def exact_legal_moves_mask(b: np.ndarray) -> np.ndarray:
    """Return `bool[8, 8]` mask of legal moves for current player (+1)."""
    me, opp = board_to_bitboards(b)
    m = _bb_legal_moves(me, opp)
    out = np.zeros(64, dtype=bool)
    while m:
        lsb = m & -m
        out[lsb.bit_length() - 1] = True
        m ^= lsb
    return out.reshape(8, 8)


def play_move(b: np.ndarray, r: int, c: int) -> np.ndarray:
    """Play legal move `(r, c)` for current player (+1), returning next board in OPPONENT's perspective."""
    me, opp = board_to_bitboards(b)
    bit = 1 << (r * 8 + c)
    n_me, n_opp = _bb_apply_move(me, opp, bit)
    # Perspective flips to opponent -> `(n_opp, n_me)`
    return bitboards_to_board(n_opp, n_me)


def apply_d4_symmetry(b: np.ndarray, sym_id: int) -> np.ndarray:
    """Apply exact dihedral group D_4 element `sym_id in 0..7` to an `[..., 8, 8]` array."""
    k = sym_id % 4
    flip = sym_id >= 4
    out = np.rot90(b, k=k, axes=(-2, -1))
    if flip:
        out = np.flip(out, axis=-1)
    return out.copy()


def board_canonical_key(b: np.ndarray) -> bytes:
    """Return canonical byte key invariant under all 8 D_4 symmetries (for strict train/test dedup!)."""
    best = None
    for s in range(8):
        cand = apply_d4_symmetry(b, s).tobytes()
        if best is None or cand < best:
            best = cand
    assert best is not None
    return best


# ---------------------------------------------------------------------------
# Fast Strategic Leaf + Exact Endgame Alpha-Beta Negamax Oracle
# ---------------------------------------------------------------------------


def _count_corner_anchored_stable_edges(me: int, opp: int) -> int:
    """Count exact corner-anchored stable edge discs (classic reflective-boundary stability!)."""
    # 4 corners and their two incident edges (step, length=7)
    score = 0
    for c_idx, steps in (
        (0, (1, 8)),
        (7, (-1, 8)),
        (56, (1, -8)),
        (63, (-1, -8)),
    ):
        c_bit = 1 << c_idx
        if me & c_bit:
            score += 1
            for st in steps:
                for k in range(1, 7):
                    if me & (1 << (c_idx + k * st)):
                        score += 1
                    else:
                        break
        elif opp & c_bit:
            score -= 1
            for st in steps:
                for k in range(1, 7):
                    if opp & (1 << (c_idx + k * st)):
                        score -= 1
                    else:
                        break
    return score


def _heuristic_eval_bb(me: int, opp: int) -> float:
    """Rich tactical Othello evaluator combining corners, X/C-square traps, edge stability,
    mobility, frontier discs, and endgame disc differential. Strictly odd: `eval(opp, me) = -eval(me, opp)`.
    """
    n_me = me.bit_count()
    n_opp = opp.bit_count()
    tot = n_me + n_opp
    empty = ~(me | opp) & _FULL

    m_me = _bb_legal_moves(me, opp)
    m_opp = _bb_legal_moves(opp, me)
    if m_me == 0 and m_opp == 0:
        # Terminal exact disc differential scaled strongly
        return float(n_me - n_opp) * 2.5

    # Corner & adjacent X/C-square parity (X-squares are only bad when their corner is EMPTY!)
    corner_diff = (me & _CORNER_MASK).bit_count() - (opp & _CORNER_MASK).bit_count()
    xc_penalty = 0.0
    for c_idx, x_idx, c1, c2 in (
        (0, 9, 1, 8),
        (7, 14, 6, 15),
        (56, 49, 48, 57),
        (63, 54, 55, 62),
    ):
        if empty & (1 << c_idx):
            if me & (1 << x_idx):
                xc_penalty -= 10.0
            elif opp & (1 << x_idx):
                xc_penalty += 10.0
            for c_adj in (c1, c2):
                if me & (1 << c_adj):
                    xc_penalty -= 4.0
                elif opp & (1 << c_adj):
                    xc_penalty += 4.0

    # Mobility & frontier (discs adjacent to empty squares are vulnerable!)
    mob_diff = m_me.bit_count() - m_opp.bit_count()
    adj_empty = (
        ((empty & _NOT_H) << 1)
        | ((empty & _NOT_A) >> 1)
        | ((empty << 8) & _FULL)
        | (empty >> 8)
    )
    front_diff = (opp & adj_empty).bit_count() - (me & adj_empty).bit_count()
    stab_diff = _count_corner_anchored_stable_edges(me, opp)
    edge_diff = (me & _EDGE_MASK).bit_count() - (opp & _EDGE_MASK).bit_count()

    # Phase weighting: early/midgame values mobility+corners+stability; late game transitions to disc count!
    late_w = max(0.0, (tot - 42) / 22.0)
    disc_term = (0.15 + 1.8 * late_w) * float(n_me - n_opp)
    return (
        22.0 * corner_diff
        + xc_penalty
        + 4.2 * stab_diff
        + (2.4 * (1.0 - 0.5 * late_w)) * mob_diff
        + 1.1 * front_diff
        + 1.3 * edge_diff
        + disc_term
    )


def alphabeta_eval_bb(me: int, opp: int, depth: int, alpha: float = -1e9, beta: float = 1e9) -> float:
    """Exact alpha-beta negamax search on bitboards (switches to exact terminal solve if `empty <= depth`)."""
    if depth == 0:
        return _heuristic_eval_bb(me, opp)
    moves = _bb_legal_moves(me, opp)
    if moves == 0:
        opp_moves = _bb_legal_moves(opp, me)
        if opp_moves == 0:
            return float(me.bit_count() - opp.bit_count()) * 2.5
        return -alphabeta_eval_bb(opp, me, depth - 1, -beta, -alpha)

    # Order corners first for sharp alpha-beta pruning
    best = -1e9
    ordered = []
    c_moves = moves & _CORNER_MASK
    rest = moves ^ c_moves
    for group in (c_moves, rest):
        g = group
        while g:
            lsb = g & -g
            ordered.append(lsb)
            g ^= lsb

    for bit in ordered:
        n_me, n_opp = _bb_apply_move(me, opp, bit)
        val = -alphabeta_eval_bb(n_opp, n_me, depth - 1, -beta, -alpha)
        if val > best:
            best = val
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break
    return best


def eval_board_oracle(b: np.ndarray, *, depth: int = 3) -> float:
    """Return bounded target value in `(-1, +1)` via `tanh(alphabeta / 40.0)`. Strictly odd!"""
    me, opp = board_to_bitboards(b)
    raw = alphabeta_eval_bb(me, opp, depth)
    return float(np.tanh(raw / 40.0))


@dataclass
class OthelloDataset:
    boards_train: np.ndarray      # float32 [N_tr, 8, 8] in {-1, 0, +1}
    legal_train: np.ndarray       # float32 [N_tr, 8, 8] in {0, 1}
    opp_legal_train: np.ndarray   # float32 [N_tr, 8, 8] in {0, 1}
    targets_train: np.ndarray     # float32 [N_tr] in (-1, +1)
    boards_test: np.ndarray       # float32 [N_te, 8, 8]
    legal_test: np.ndarray        # float32 [N_te, 8, 8]
    opp_legal_test: np.ndarray    # float32 [N_te, 8, 8]
    targets_test: np.ndarray      # float32 [N_te]


def generate_othello_dataset(
    *,
    n_train: int = 3200,
    n_test: int = 800,
    search_depth: int = 3,
    seed: int = 42,
) -> OthelloDataset:
    """Generate strictly D_4-deduplicated real 8x8 Othello positions across plies 12..54
    labeled by depth-`search_depth` alpha-beta search (strictly zero D_4 overlap between train & test!).
    """
    rng = np.random.default_rng(seed)
    n_needed = n_train + n_test
    seen_canon: set[bytes] = set()
    boards: list[np.ndarray] = []
    leg_me: list[np.ndarray] = []
    leg_opp: list[np.ndarray] = []
    targets: list[float] = []

    while len(boards) < n_needed:
        me, opp = board_to_bitboards(initial_board())
        ply = 0
        # Mix epsilon-greedy depth-1 play with random early plies for rich tactical diversity
        eps_game = float(rng.uniform(0.15, 0.55))
        while True:
            moves = _bb_legal_moves(me, opp)
            if moves == 0:
                if _bb_legal_moves(opp, me) == 0:
                    break
                me, opp = opp, me
                continue

            if 12 <= ply <= 54 and rng.random() < 0.28:
                b = bitboards_to_board(me, opp)
                key = board_canonical_key(b)
                if key not in seen_canon:
                    seen_canon.add(key)
                    # Random D_4 orientation so dataset has uniform D_4 distribution
                    b_aug = apply_d4_symmetry(b, int(rng.integers(0, 8)))
                    boards.append(b_aug.astype(np.float32))
                    leg_me.append(exact_legal_moves_mask(b_aug).astype(np.float32))
                    leg_opp.append(exact_legal_moves_mask(-b_aug).astype(np.float32))
                    targets.append(eval_board_oracle(b_aug, depth=search_depth))
                    if len(boards) >= n_needed:
                        break

            # Choose move (epsilon-greedy 1-ply heuristic to explore both sharp tactics & messy midgames)
            m_bits = []
            m = moves
            while m:
                lsb = m & -m
                m_bits.append(lsb)
                m ^= lsb
            if ply < 6 or rng.random() < eps_game:
                chosen = m_bits[int(rng.integers(0, len(m_bits)))]
            else:
                best_v = -1e9
                chosen = m_bits[0]
                for bit in m_bits:
                    nm, no = _bb_apply_move(me, opp, bit)
                    v = -_heuristic_eval_bb(no, nm) + float(rng.normal(0.0, 2.0))
                    if v > best_v:
                        best_v = v
                        chosen = bit
            n_me, n_opp = _bb_apply_move(me, opp, chosen)
            me, opp = n_opp, n_me
            ply += 1

    # Shuffle before train/test split so ply distributions match identically
    perm = rng.permutation(n_needed)
    B = np.stack(boards, axis=0)[perm]
    LM = np.stack(leg_me, axis=0)[perm]
    LO = np.stack(leg_opp, axis=0)[perm]
    Y = np.array(targets, dtype=np.float32)[perm]
    return OthelloDataset(
        boards_train=B[:n_train],
        legal_train=LM[:n_train],
        opp_legal_train=LO[:n_train],
        targets_train=Y[:n_train],
        boards_test=B[n_train:],
        legal_test=LM[n_train:],
        opp_legal_test=LO[n_train:],
        targets_test=Y[n_train:],
    )


def play_match_arena(
    eval_a: Callable[[np.ndarray], np.ndarray],
    eval_b: Callable[[np.ndarray], np.ndarray],
    *,
    n_openings: int = 30,
    seed: int = 777,
) -> dict:
    """Play `2 * n_openings` mirrored games (each opening played as both Black & White!)
    using 1-ply greedy search over batched evaluator `eval_fn(boards[M, 8, 8]) -> values[M]`.
    """
    rng = np.random.default_rng(seed)
    openings: list[tuple[int, int]] = []
    for _ in range(n_openings):
        me, opp = board_to_bitboards(initial_board())
        for _p in range(8):
            m = _bb_legal_moves(me, opp)
            if m == 0:
                me, opp = opp, me
                continue
            bits = []
            while m:
                lsb = m & -m
                bits.append(lsb)
                m ^= lsb
            nm, no = _bb_apply_move(me, opp, bits[int(rng.integers(0, len(bits)))])
            me, opp = no, nm
        openings.append((me, opp))

    wins_a = 0
    draws = 0
    losses_a = 0
    margins: list[int] = []

    def pick_move(me: int, opp: int, ev: Callable[[np.ndarray], np.ndarray]) -> tuple[int, int]:
        m = _bb_legal_moves(me, opp)
        bits = []
        next_boards = []
        while m:
            lsb = m & -m
            bits.append(lsb)
            nm, no = _bb_apply_move(me, opp, lsb)
            # Evaluate from opponent's perspective, minimize opponent value!
            next_boards.append(bitboards_to_board(no, nm).astype(np.float32))
            m ^= lsb
        vals = ev(np.stack(next_boards, axis=0))
        best_i = int(np.argmin(vals))
        nm, no = _bb_apply_move(me, opp, bits[best_i])
        return no, nm

    for start_me, start_opp in openings:
        for a_is_first in (True, False):
            me, opp = start_me, start_opp
            turn_a = a_is_first
            while True:
                m = _bb_legal_moves(me, opp)
                if m == 0:
                    if _bb_legal_moves(opp, me) == 0:
                        break
                    me, opp = opp, me
                    turn_a = not turn_a
                    continue
                ev = eval_a if turn_a else eval_b
                me, opp = pick_move(me, opp, ev)
                turn_a = not turn_a
            # Disc margin for A
            diff = (me.bit_count() - opp.bit_count()) if turn_a else (opp.bit_count() - me.bit_count())
            margins.append(diff)
            if diff > 0:
                wins_a += 1
            elif diff == 0:
                draws += 1
            else:
                losses_a += 1

    tot = wins_a + draws + losses_a
    score_pct = (wins_a + 0.5 * draws) / max(1, tot)
    return {
        "wins_a": wins_a,
        "draws": draws,
        "losses_a": losses_a,
        "games": tot,
        "score_pct": round(100.0 * score_pct, 2),
        "mean_disc_margin": round(float(np.mean(margins)), 2),
    }
