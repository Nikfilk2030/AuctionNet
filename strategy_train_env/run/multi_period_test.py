import numpy as np
import math
import logging
import glob
import os
import sys

# Add path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bidding_train_env.strategy import PlayerBiddingStrategy
from bidding_train_env.offline_eval.test_dataloader import TestDataLoader
from bidding_train_env.offline_eval.offline_env import OfflineEnv

# Configure logging
logging.basicConfig(
    level=logging.WARNING,  # Reduced logging for cleaner output
    format="[%(asctime)s] [%(name)s] [%(filename)s(%(lineno)d)] [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def getScore_neurips(reward, cpa, cpa_constraint):
    beta = 2
    penalty = 1
    if cpa > cpa_constraint:
        coef = cpa_constraint / (cpa + 1e-10)
        penalty = pow(coef, beta)
    return penalty * reward


def run_single_test(file_path, period_name):
    """Run test on a single period"""
    try:
        data_loader = TestDataLoader(file_path=file_path)
        env = OfflineEnv()
        agent = PlayerBiddingStrategy()

        keys, test_dict = data_loader.keys, data_loader.test_dict
        key = keys[0]
        num_timeStepIndex, pValues, pValueSigmas, leastWinningCosts = data_loader.mock_data(key)
        rewards = np.zeros(num_timeStepIndex)
        history = {
            'historyBids': [],
            'historyAuctionResult': [],
            'historyImpressionResult': [],
            'historyLeastWinningCost': [],
            'historyPValueInfo': []
        }

        for timeStep_index in range(num_timeStepIndex):
            pValue = pValues[timeStep_index]
            pValueSigma = pValueSigmas[timeStep_index]
            leastWinningCost = leastWinningCosts[timeStep_index]

            if agent.remaining_budget < env.min_remaining_budget:
                bid = np.zeros(pValue.shape[0])
            else:
                bid = agent.bidding(timeStep_index, pValue, pValueSigma, history["historyPValueInfo"],
                                    history["historyBids"],
                                    history["historyAuctionResult"], history["historyImpressionResult"],
                                    history["historyLeastWinningCost"])

            tick_value, tick_cost, tick_status, tick_conversion = env.simulate_ad_bidding(pValue, pValueSigma, bid,
                                                                                          leastWinningCost)

            # Handling over-cost
            over_cost_ratio = max((np.sum(tick_cost) - agent.remaining_budget) / (np.sum(tick_cost) + 1e-4), 0)
            while over_cost_ratio > 0:
                pv_index = np.where(tick_status == 1)[0]
                if len(pv_index) == 0:
                    break
                dropped_pv_index = np.random.choice(pv_index, int(math.ceil(pv_index.shape[0] * over_cost_ratio)),
                                                    replace=False)
                bid[dropped_pv_index] = 0
                tick_value, tick_cost, tick_status, tick_conversion = env.simulate_ad_bidding(pValue, pValueSigma, bid,
                                                                                              leastWinningCost)
                over_cost_ratio = max((np.sum(tick_cost) - agent.remaining_budget) / (np.sum(tick_cost) + 1e-4), 0)

            agent.remaining_budget -= np.sum(tick_cost)
            rewards[timeStep_index] = np.sum(tick_conversion)
            temHistoryPValueInfo = [(pValue[i], pValueSigma[i]) for i in range(pValue.shape[0])]
            history["historyPValueInfo"].append(np.array(temHistoryPValueInfo))
            history["historyBids"].append(bid)
            history["historyLeastWinningCost"].append(leastWinningCost)
            temAuctionResult = np.array(
                [(tick_status[i], tick_status[i], tick_cost[i]) for i in range(tick_status.shape[0])])
            history["historyAuctionResult"].append(temAuctionResult)
            temImpressionResult = np.array([(tick_conversion[i], tick_conversion[i]) for i in range(pValue.shape[0])])
            history["historyImpressionResult"].append(temImpressionResult)

        all_reward = np.sum(rewards)
        all_cost = agent.budget - agent.remaining_budget
        cpa_real = all_cost / (all_reward + 1e-10)
        cpa_constraint = agent.cpa
        score = getScore_neurips(all_reward, cpa_real, cpa_constraint)

        return {
            'period': period_name,
            'strategy': agent.name,
            'total_reward': all_reward,
            'total_cost': all_cost,
            'cpa_real': cpa_real,
            'cpa_constraint': cpa_constraint,
            'score': score,
            'budget_used_pct': (all_cost / agent.budget) * 100,
            'efficiency': score / (all_cost + 1e-10)  # Score per dollar spent
        }
    except Exception as e:
        return {
            'period': period_name,
            'error': str(e)
        }


def run_multi_period_test():
    """Run tests on all available periods"""
    traffic_dir = '../data/traffic/'
    period_files = sorted(glob.glob(os.path.join(traffic_dir, 'period-*.csv')))

    if not period_files:
        print("❌ No period files found in", traffic_dir)
        return

    print(f"🚀 **MULTI-PERIOD TESTING** - Found {len(period_files)} periods")
    print("=" * 80)

    results = []
    for file_path in period_files:
        period_name = os.path.basename(file_path).replace('.csv', '')
        print(f"Testing {period_name}...", end=' ')
        result = run_single_test(file_path, period_name)
        if 'error' in result:
            print(f"❌ Error: {result['error']}")
        else:
            print(f"✅ Reward: {result['total_reward']:.1f}, Score: {result['score']:.6f}")
        results.append(result)

    # Print summary
    print("\n" + "=" * 80)
    print("📊 **COMPREHENSIVE RESULTS SUMMARY**")
    print("=" * 80)

    valid_results = [r for r in results if 'error' not in r]
    if not valid_results:
        print("❌ No valid results")
        return

    strategy_name = valid_results[0]['strategy']
    total_reward = sum(r['total_reward'] for r in valid_results)
    total_cost = sum(r['total_cost'] for r in valid_results)
    avg_score = np.mean([r['score'] for r in valid_results])
    avg_cpa = np.mean([r['cpa_real'] for r in valid_results])
    conversion_periods = sum(1 for r in valid_results if r['total_reward'] > 0)

    print(f"🎯 **Strategy:** {strategy_name}")
    print(f"📈 **Overall Performance:**")
    print(f"   • Total Periods: {len(valid_results)}")
    print(f"   • Periods with Conversions: {conversion_periods}/{len(valid_results)} ({100*conversion_periods/len(valid_results):.1f}%)")
    print(f"   • Total Rewards: {total_reward:.1f}")
    print(f"   • Total Cost: {total_cost:.2f}")
    print(f"   • Average Score: {avg_score:.6f}")
    print(f"   • Average CPA: {avg_cpa:.2f}")
    print(f"   • Cost Efficiency: {total_reward/total_cost:.6f} rewards per $")

    print(f"\n📋 **Period-by-Period Results:**")
    print("Period    | Reward | Cost    | CPA      | Score      | Efficiency")
    print("-" * 65)
    for r in valid_results:
        if 'error' not in r:
            print(f"{r['period']:9} | {r['total_reward']:6.1f} | {r['total_cost']:7.2f} | {r['cpa_real']:8.2f} | {r['score']:10.6f} | {r['efficiency']:10.6f}")

    return results


if __name__ == '__main__':
    run_multi_period_test()
