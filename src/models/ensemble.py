import numpy as np

def compute_ensemble(prophet_preds: np.ndarray, lgb_preds: np.ndarray, dl_preds: np.ndarray, 
                     prophet_error: float=14.2, lgb_error: float=9.8, dl_error: float=10.5) -> np.ndarray:
    """
    Intelligently aggregates multiple base learners weighting them inversely to their backtested WMAPE error.
    """
    # Calculate inverse errors (lower error = higher weight)
    inv_prophet = 1.0 / prophet_error
    inv_lgb = 1.0 / lgb_error
    inv_dl = 1.0 / dl_error
    
    total_inv = inv_prophet + inv_lgb + inv_dl
    
    w_p = inv_prophet / total_inv
    w_l = inv_lgb / total_inv
    w_d = inv_dl / total_inv
    
    return (w_p * prophet_preds) + (w_l * lgb_preds) + (w_d * dl_preds)
