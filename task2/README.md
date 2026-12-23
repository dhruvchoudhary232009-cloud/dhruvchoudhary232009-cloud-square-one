# Task 2: Chess Bot

A pure algorithmic chess bot implemented in `python-chess` with no neural network, external weights, or pickle files.

## Approach
- **Search:** Depth-3 Minimax with Alpha-Beta pruning to search ahead efficiently while cutting off inferior branches early.
- **Move Ordering:** Legal moves are sorted with captures first to maximize alpha-beta pruning.
- **Quiescence Capture Check:** A shallow 1-ply capture scan (`check_captures`) runs at `depth == 0` to reduce horizon-effect blunders (e.g., hanging a piece immediately after the search stops).
- **Evaluation:** Combines standard centipawn material values with 64-square Piece-Square Tables (`TABLES`) for pawns, knights, bishops, rooks, queens, and kings to encourage center control, piece development, pawn advancement, and king safety without extra search overhead.
- **Time Management:** Enforces a hard `0.80s` cutoff per move inside `get_move` using `time.perf_counter()`, leaving a `0.20s` buffer under the `1.0s` per-move limit.

## Training Data & External References
- **Training Data:** None (no ML model or pre-trained weights used).
- **External References:** Standard Alpha-Beta Minimax and Piece-Square Table (Simplified Evaluation Function) conventions.