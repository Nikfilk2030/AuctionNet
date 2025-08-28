import numpy as np
from simul_bidding_env.strategy.base_bidding_strategy import BaseBiddingStrategy


class CoolPidBiddingStrategy(BaseBiddingStrategy):
    """
    Advanced PID Controller for Bidding Strategy with Uniform Budget Distribution

    Implements full PID control with:
    - P (Proportional): k_p * e(t) - responds to current error
    - I (Integral): k_i * ∑e(τ) - eliminates accumulated error
    - D (Differential): k_d * (e(t) - e(t-1)) - predicts future error

    Target: Uniform budget distribution over time
    Error: e(t) = target_spent(t) - actual_spent(t)
    """

    def __init__(self, budget=100, name="CoolPID-Controller", cpa=1, category=0,
                 exp_tempral_ratio=np.ones(48), k_p=0.5, k_i=0.05, k_d=0.2):
        super().__init__()
        self.budget = budget
        self.remaining_budget = budget
        self.name = name
        self.cpa = cpa
        self.category = category
        self.total_ticks = len(exp_tempral_ratio)
        self.expected_distribution = exp_tempral_ratio / exp_tempral_ratio.sum()

        # PID Parameters (more conservative)
        self.k_p = k_p  # Proportional gain
        self.k_i = k_i  # Integral gain (smaller for stability)
        self.k_d = k_d  # Differential gain

        # PID State variables
        self.error_history = []  # For integral component
        self.previous_error = 0.0  # For differential component
        self.spent_history = []  # Track actual spending
        self.last_remaining_budget = budget

        # Base bidding parameters (more aggressive like original PID)
        self.base_alpha = 15.0  # Base multiplier for pValues
        self.alpha = self.base_alpha  # Current alpha value
        self.min_alpha = 1.0    # Higher minimum to stay competitive
        self.max_alpha = 100.0  # Higher maximum for aggressive bidding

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
        # Should spend (time_step + 1) / total_ticks of budget by step time_step
        return self.budget * (time_step + 1) / self.total_ticks

    def _calculate_actual_spent(self):
        """Calculate actual cumulative spending so far"""
        return self.budget - self.remaining_budget

    def _calculate_error(self, time_step):
        """Calculate error: positive = underspending, negative = overspending"""
        target_spent = self._calculate_target_spent(time_step)
        actual_spent = self._calculate_actual_spent()
        error = target_spent - actual_spent
        # Normalize error by budget
        normalized_error = error / self.budget if self.budget > 0 else 0
        return normalized_error

    def _calculate_pid_adjustment(self, current_error):
        """Calculate PID controller adjustment (multiplicative factor)"""
        # Proportional component
        p_component = self.k_p * current_error

        # Integral component (sum of recent errors with limited history)
        self.error_history.append(current_error)
        if len(self.error_history) > 5:  # Keep only recent 5 errors
            self.error_history.pop(0)
        i_component = self.k_i * sum(self.error_history)

        # Differential component (rate of change of error)
        d_component = self.k_d * (current_error - self.previous_error)

        # Update previous error for next iteration
        self.previous_error = current_error

        # Total PID signal
        pid_signal = p_component + i_component + d_component

        # Convert to multiplicative factor (inspired by original PID)
        if pid_signal > 0.05:  # Underspending - increase alpha
            multiplier = 1.0 + min(pid_signal * 3, 0.2)  # Max 20% increase per step
        elif pid_signal < -0.05:  # Overspending - decrease alpha
            multiplier = 1.0 - min(-pid_signal * 3, 0.3)  # Max 30% decrease per step
        else:
            multiplier = 1.0  # Small errors don't change alpha

        # Ensure multiplier is reasonable
        multiplier = max(0.5, min(multiplier, 2.0))

        return multiplier, p_component, i_component, d_component

    def bidding(self, timeStepIndex, pValues, pValueSigmas, historyPValueInfo, historyBid,
                historyAuctionResult, historyImpressionResult, historyLeastWinningCost):
        """
        Generate bids using PID controller

        Args:
            timeStepIndex: Current time step (0-47)
            pValues: Array of predicted values for ad opportunities
            pValueSigmas: Array of value uncertainties
            historyPValueInfo: Historical p-value information
            historyBid: Historical bidding information
            historyAuctionResult: Historical auction results
            historyImpressionResult: Historical impression results
            historyLeastWinningCost: Historical least winning costs

        Returns:
            bids: Array of bid amounts for each ad opportunity
        """

        # Calculate current error
        current_error = self._calculate_error(timeStepIndex)

        # Calculate PID adjustment
        multiplier, p_comp, i_comp, d_comp = self._calculate_pid_adjustment(current_error)

        # Update alpha using multiplicative factor
        if timeStepIndex == 0:
            self.alpha = self.base_alpha
        else:
            self.alpha *= multiplier

        # Apply bounds to prevent extreme bidding
        self.alpha = np.clip(self.alpha, self.min_alpha, self.max_alpha)

        # Generate bids proportional to predicted values
        bids = self.alpha * pValues

        # Ensure no negative bids
        bids = np.maximum(bids, 0)

        # Debug logging (commented out for performance)
        # print(f"Step {timeStepIndex}: Error={current_error:.4f}, "
        #       f"P={p_comp:.4f}, I={i_comp:.4f}, D={d_comp:.4f}, "
        #       f"Mult={multiplier:.3f}, Alpha={self.alpha:.3f}, Remaining={self.remaining_budget:.1f}")

        return bids

    def get_strategy_info(self):
        """Return strategy information for analysis"""
        return {
            'name': self.name,
            'k_p': self.k_p,
            'k_i': self.k_i,
            'k_d': self.k_d,
            'base_alpha': self.base_alpha,
            'error_history': self.error_history.copy(),
            'spent_history': self.spent_history.copy()
        }
