import numpy as np
import sys
import os

# Add the parent directory to the path to import from simul_bidding_env
sys.path.append(os.path.join(os.path.dirname(__file__), '../../../'))
from simul_bidding_env.strategy.coolpid_bidding_strategy import CoolPidBiddingStrategy as BaseCoolPidBiddingStrategy


class CoolPidBiddingStrategy(BaseCoolPidBiddingStrategy):
    """
    Wrapper for CoolPID strategy to work with training environment
    """

    def __init__(self, budget=100, name="CoolPID-PlayerStrategy", cpa=1, category=0,
                 exp_tempral_ratio=np.ones(48), k_p=1.0, k_i=0.1, k_d=0.5):
        super().__init__(budget, name, cpa, category, exp_tempral_ratio, k_p, k_i, k_d)

    def action(self, tickIndex, budget, remaining_budget, pv_pvalues, HistoryPv,
               HistoryBid, HistoryStatus, HistoryReward, HistoryMarketprice):
        """
        Wrapper method for training environment compatibility
        """
        # Update our internal state
        self.remaining_budget = remaining_budget

        # Call the main bidding method
        return self.bidding(
            timeStepIndex=tickIndex,
            pValues=pv_pvalues,
            pValueSigmas=None,  # Not used in our implementation
            historyPValueInfo=HistoryPv,
            historyBid=HistoryBid,
            historyAuctionResult=HistoryStatus,
            historyImpressionResult=HistoryReward,
            historyLeastWinningCost=HistoryMarketprice
        )
