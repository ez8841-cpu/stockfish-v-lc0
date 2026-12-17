Analysis of chess engines Stockfish and Leela Chess Zero (Lc0). Comparisons against Syzygy 5-piece endgame tablebases 

Settings: 
Stockfish 19
Lc0 v0.32.0, network t3-512`x15x16h-distill2-swa-03477500

Considering 22,000 total positions, 200 from each of the 110 unique material configurations. 
data/full_s1_sf1.0s_lc0n800 contains following important information for each position:
- Material configuration (e.g. KRNvKQ)
- Player to move (white or black)
- Tablebase class (win, draw, or loss)
- Tablebase set of optimal moves
- Stockfish top 3 moves and WDL prediction for each
- Leela top 3 moves and WDL prediction for each

Analysis metrics:
- Move Accuracy: Considering top min(3,n) moves, where n is the number of optimal moves given in the tablebase. Engine is correct if all of those top moves of interest are in the set of tablebase optimal moves.
- WDL Probability Score: Again considering top min(3,n) moves. Take the WDL probability component corresponding to the true tablebase result (0/994/6 prediction for a draw earns score 0.994), averaged over all such moves. Averages then taken over all positions, WDL states, and configurations.
- WDL Classification Score: Looking only at the top move, considering whether the WDL state with the highest weight is the true tablebase prediction. Averages then taken over all positions, WDL states, and configurations.

Work affiliated with Princeton University Writing Seminar
