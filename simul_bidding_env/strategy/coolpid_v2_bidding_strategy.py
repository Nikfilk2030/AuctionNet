import numpy as np
from simul_bidding_env.strategy.base_bidding_strategy import BaseBiddingStrategy


class CoolPidV2BiddingStrategy(BaseBiddingStrategy):
    """
    CoolPID v2.0 - Enhanced PID Controller for Real-World Bidding

    Key improvements over v1.0:
    - More conservative bidding parameters
    - Better CPA constraint handling
    - Value-based bid scaling
    - Enhanced stability for low-conversion environments

    Implements full PID control with:
    - P (Proportional): k_p * e(t) - responds to current error
    - I (Integral): k_i * ∑e(τ) - eliminates accumulated error
    - D (Differential): k_d * (e(t) - e(t-1)) - predicts future error

    Target: Uniform budget distribution over time
    Error: e(t) = target_spent(t) - actual_spent(t)
    """

    def __init__(self, budget=100, name="CoolPID-v2.0", cpa=2, category=0,
                 exp_tempral_ratio=np.ones(48), k_p=0.3, k_i=0.02, k_d=0.1):
        super().__init__()
        self.budget = budget
        self.remaining_budget = budget
        self.name = name
        self.cpa = cpa  # Realistic CPA constraint
        self.category = category
        self.total_ticks = len(exp_tempral_ratio)
        self.expected_distribution = exp_tempral_ratio / exp_tempral_ratio.sum()

        # PID Parameters (tuned for real-world performance)
        self.k_p = k_p  # Reduced proportional gain for stability
        self.k_i = k_i  # Very low integral to prevent oscillation
        self.k_d = k_d  # Moderate derivative for prediction

        # PID State variables
        self.error_history = []
        self.previous_error = 0.0
        self.spent_history = []
        self.last_remaining_budget = budget

        # Conservative bidding parameters
        self.base_alpha = 2.0   # Much more conservative base
        self.alpha = self.base_alpha
        self.min_alpha = 0.1    # Very conservative minimum
        self.max_alpha = 15.0   # Reduced maximum for safety

    def reset(self):
        """Reset strategy state for new episode"""
        self.remaining_budget = self.budget
        self.error_history = []
        self.previous_error = 0.0
        self.spent_history = []
        self.last_remaining_budget = self.budget
        self.alpha = self.base_alpha

    def _calculate_target_spent(self, time_step):
        """Calculate target cumulative spending at given time step"""
        return self.budget * (time_step + 1) / self.total_ticks

    def _calculate_actual_spent(self):
        """Calculate actual cumulative spending so far"""
        return self.budget - self.remaining_budget

    def _calculate_error(self, time_step):
        """Calculate normalized error"""
        target_spent = self._calculate_target_spent(time_step)
        actual_spent = self._calculate_actual_spent()
        error = target_spent - actual_spent
        normalized_error = error / self.budget if self.budget > 0 else 0
        return normalized_error

    def _calculate_pid_adjustment(self, current_error):
        """Calculate conservative PID adjustment"""
        # Proportional component
        p_component = self.k_p * current_error

        # Integral component with larger history for stability
        self.error_history.append(current_error)
        if len(self.error_history) > 10:  # Keep more history
            self.error_history.pop(0)
        i_component = self.k_i * sum(self.error_history)

        # Derivative component
        d_component = self.k_d * (current_error - self.previous_error)
        self.previous_error = current_error

        # Combined PID signal
        pid_signal = p_component + i_component + d_component

        # Very conservative adjustments for real data
        if pid_signal > 0.02:  # Small threshold for underspending
            multiplier = 1.0 + min(pid_signal * 1.5, 0.1)  # Max 10% increase
        elif pid_signal < -0.02:  # Small threshold for overspending
            multiplier = 1.0 - min(-pid_signal * 1.5, 0.15)  # Max 15% decrease
        else:
            multiplier = 1.0  # Minimal adjustment for small errors

        # Tight bounds for stability
        multiplier = max(0.7, min(multiplier, 1.4))

        return multiplier, p_component, i_component, d_component

    def bidding(self, timeStepIndex, pValues, pValueSigmas, historyPValueInfo, historyBid,
                historyAuctionResult, historyImpressionResult, historyLeastWinningCost):
        """Generate conservative, value-based bids using PID controller"""

        # Calculate current error and PID adjustment
        current_error = self._calculate_error(timeStepIndex)
        multiplier, p_comp, i_comp, d_comp = self._calculate_pid_adjustment(current_error)

        # Update alpha using PID
        if timeStepIndex == 0:
            self.alpha = self.base_alpha
        else:
            self.alpha *= multiplier

        # Apply conservative bounds
        self.alpha = np.clip(self.alpha, self.min_alpha, self.max_alpha)

        # Value-based bid calculation
        # Scale by pValue magnitude to avoid overpaying for low-value impressions
        if len(pValues) > 0 and pValues.mean() > 0:
            value_scaling = np.minimum(1.0, pValues / pValues.max())  # Normalize to [0,1]
            base_bids = self.alpha * pValues * value_scaling  # Favor higher-value impressions
        else:
            base_bids = self.alpha * pValues

        # Conservative budget management
        remaining_steps = max(1, self.total_ticks - timeStepIndex)
        opportunities_per_step = len(pValues) if len(pValues) > 0 else 1
        max_total_bid_per_step = self.remaining_budget / remaining_steps * 0.8  # Use only 80% per step
        max_bid_per_opportunity = max_total_bid_per_step / opportunities_per_step

        # Apply per-bid cap
        bids = np.minimum(base_bids, max_bid_per_opportunity)

        # Apply CPA-based constraint
        # Don't bid more than target CPA for any single impression
        cpa_constrained_bids = np.minimum(bids, self.cpa * pValues)

        # Ensure non-negative bids
        final_bids = np.maximum(cpa_constrained_bids, 0)

        return final_bids

    def get_strategy_info(self):
        """Return strategy information for analysis"""
        return {
            'name': self.name,
            'version': '2.0',
            'k_p': self.k_p,
            'k_i': self.k_i,
            'k_d': self.k_d,
            'base_alpha': self.base_alpha,
            'current_alpha': self.alpha,
            'remaining_budget': self.remaining_budget,
            'error_history': self.error_history.copy(),
            'improvements': [
                'Conservative bidding parameters',
                'Value-based bid scaling',
                'CPA constraint enforcement',
                'Enhanced budget management',
                'Stability optimizations'
            ]
        }
