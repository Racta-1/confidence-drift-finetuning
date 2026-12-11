"""ftdrift: how fine-tuning changes the reliability of confidence estimators (RQ1).

Fine-tune a vision-language model, save checkpoints along the way, score the same
fixed set of cases at every checkpoint with standard confidence estimators, and
track how each estimator's reliability (and each case's confidence) changes.
"""
__version__ = "0.1.0"
