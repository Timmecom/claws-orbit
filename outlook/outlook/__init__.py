"""Orbit Wars time-series outlook model.

Supervised multi-output regression that, from a 10-step look-back window,
predicts each player's net ship/planet/production gain 15 steps ahead.
Built to eventually replace the hand-tuned MCTS cutoff evaluator.
"""
