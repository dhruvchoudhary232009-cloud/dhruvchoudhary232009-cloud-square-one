import time
import chess

PIECE_VAL = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

PAWN_PST = [
     0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
     5,  5, 10, 25, 25, 10,  5,  5,
     0,  0,  0, 20, 20,  0,  0,  0,
     5, -5,-10,  0,  0,-10, -5,  5,
     5, 10, 10,-20,-20, 10, 10,  5,
     0,  0,  0,  0,  0,  0,  0,  0,
]

KNIGHT_PST = [
   -50,-40,-30,-30,-30,-30,-40,-50,
   -40,-20,  0,  0,  0,  0,-20,-40,
   -30,  0, 10, 15, 15, 10,  0,-30,
   -30,  5, 15, 20, 20, 15,  5,-30,
   -30,  0, 15, 20, 20, 15,  0,-30,
   -30,  5, 10, 15, 15, 10,  5,-30,
   -40,-20,  0,  5,  5,  0,-20,-40,
   -50,-40,-30,-30,-30,-30,-40,-50,
]

BISHOP_PST = [
   -20,-10,-10,-10,-10,-10,-10,-20,
   -10,  0,  0,  0,  0,  0,  0,-10,
   -10,  0,  5, 10, 10,  5,  0,-10,
   -10,  5,  5, 10, 10,  5,  5,-10,
   -10,  0, 10, 10, 10, 10,  0,-10,
   -10, 10, 10, 10, 10, 10, 10,-10,
   -10,  5,  0,  0,  0,  0,  5,-10,
   -20,-10,-10,-10,-10,-10,-10,-20,
]

ROOK_PST = [
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10, 10, 10, 10, 10,  5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
     0,  0,  0,  5,  5,  0,  0,  0,
]

QUEEN_PST = [
   -20,-10,-10, -5, -5,-10,-10,-20,
   -10,  0,  0,  0,  0,  0,  0,-10,
   -10,  0,  5,  5,  5,  5,  0,-10,
    -5,  0,  5,  5,  5,  5,  0, -5,
     0,  0,  5,  5,  5,  5,  0, -5,
   -10,  5,  5,  5,  5,  5,  0,-10,
   -10,  0,  5,  0,  0,  0,  0,-10,
   -20,-10,-10, -5, -5,-10,-10,-20,
]

KING_PST = [
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -20,-30,-30,-40,-40,-30,-30,-20,
   -10,-20,-20,-20,-20,-20,-20,-10,
    20, 20,  0,  0,  0,  0, 20, 20,
    20, 30, 10,  0,  0, 10, 30, 20,
]

PST = {
    chess.PAWN: PAWN_PST,
    chess.KNIGHT: KNIGHT_PST,
    chess.BISHOP: BISHOP_PST,
    chess.ROOK: ROOK_PST,
    chess.QUEEN: QUEEN_PST,
    chess.KING: KING_PST,
}


def evaluate(board):
    if board.is_checkmate():
        return -99999 if board.turn else 99999
    if board.is_stalemate() or board.is_insufficient_material():
        return 0

    score = 0
    for sq, piece in board.piece_map().items():
        val = PIECE_VAL[piece.piece_type]
        if piece.color == chess.WHITE:
            score += val + PST[piece.piece_type][chess.square_mirror(sq)]
        else:
            score -= val + PST[piece.piece_type][sq]
    return score


def ordered_moves(board):
    return sorted(board.legal_moves, key=board.is_capture, reverse=True)


def quiescence(board, alpha, beta, maximizingPlayer, q_depth=1):
    stand_pat = evaluate(board)
    if q_depth == 0:
        return stand_pat

    if maximizingPlayer:
        if stand_pat >= beta:
            return beta
        alpha = max(alpha, stand_pat)
        for move in board.legal_moves:
            if not board.is_capture(move):
                continue
            board.push(move)
            ev = quiescence(board, alpha, beta, False, q_depth - 1)
            board.pop()
            if ev >= beta:
                return beta
            alpha = max(alpha, ev)
        return alpha
    else:
        if stand_pat <= alpha:
            return alpha
        beta = min(beta, stand_pat)
        for move in board.legal_moves:
            if not board.is_capture(move):
                continue
            board.push(move)
            ev = quiescence(board, alpha, beta, True, q_depth - 1)
            board.pop()
            if ev <= alpha:
                return alpha
            beta = min(beta, ev)
        return beta


def minimax(board, depth, alpha, beta, maximizingPlayer):
    if board.is_game_over():
        return evaluate(board)
    if depth == 0:
        return quiescence(board, alpha, beta, maximizingPlayer)

    if maximizingPlayer:
        maxEval = float('-inf')
        for move in ordered_moves(board):
            board.push(move)
            ev = minimax(board, depth - 1, alpha, beta, False)
            board.pop()
            maxEval = max(maxEval, ev)
            alpha = max(alpha, ev)
            if beta <= alpha:
                break
        return maxEval
    else:
        minEval = float('inf')
        for move in ordered_moves(board):
            board.push(move)
            ev = minimax(board, depth - 1, alpha, beta, True)
            board.pop()
            minEval = min(minEval, ev)
            beta = min(beta, ev)
            if beta <= alpha:
                break
        return minEval


def get_move(fen: str) -> str:
    board = chess.Board(fen)
    maximizing = board.turn == chess.WHITE
    moves = ordered_moves(board)
    best_move = moves[0]
    best_eval = float('-inf') if maximizing else float('inf')
    alpha, beta = float('-inf'), float('inf')
    deadline = time.perf_counter() + 0.80

    for move in moves:
        if time.perf_counter() >= deadline:
            break
        board.push(move)
        ev = minimax(board, 2, alpha, beta, not maximizing)
        board.pop()

        if maximizing:
            if ev > best_eval:
                best_eval, best_move = ev, move
            alpha = max(alpha, ev)
        else:
            if ev < best_eval:
                best_eval, best_move = ev, move
            beta = min(beta, ev)

    return best_move.uci()