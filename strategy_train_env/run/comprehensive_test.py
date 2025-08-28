import numpy as np
import math
import logging
import glob
import os
import sys

# Add path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bidding_train_env.offline_eval.test_dataloader import TestDataLoader
from bidding_train_env.offline_eval.offline_env import OfflineEnv

# Configure logging
logging.basicConfig(
    level=logging.ERROR,  # Only show errors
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


def test_strategy(strategy_module, strategy_class, strategy_name):
    """Test a specific strategy on all periods"""
    try:
        # Import the strategy
        module = __import__(f'bidding_train_env.strategy.{strategy_module}', fromlist=[strategy_class])
        StrategyClass = getattr(module, strategy_class)

        traffic_dir = '../data/traffic/'
        period_files = sorted(glob.glob(os.path.join(traffic_dir, 'period-*.csv')))

        results = []
        total_reward = 0
        total_cost = 0
        conversion_periods = 0
        scores = []

        for file_path in period_files:
            period_name = os.path.basename(file_path).replace('.csv', '')

            try:
                data_loader = TestDataLoader(file_path=file_path)
                env = OfflineEnv()
                agent = StrategyClass()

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

                period_reward = np.sum(rewards)
                period_cost = agent.budget - agent.remaining_budget
                cpa_real = period_cost / (period_reward + 1e-10)
                cpa_constraint = agent.cpa
                score = getScore_neurips(period_reward, cpa_real, cpa_constraint)

                total_reward += period_reward
                total_cost += period_cost
                if period_reward > 0:
                    conversion_periods += 1
                scores.append(score)

            except Exception as e:
                print(f"  ❌ Error in {period_name}: {str(e)}")
                continue

        # Calculate summary statistics
        success_rate = (conversion_periods / len(period_files)) * 100 if period_files else 0
        avg_score = np.mean(scores) if scores else 0
        avg_cpa = total_cost / (total_reward + 1e-10) if total_reward > 0 else float('inf')
        efficiency = total_reward / total_cost if total_cost > 0 else 0

        return {
            'strategy': strategy_name,
            'total_reward': total_reward,
            'total_cost': total_cost,
            'success_rate': success_rate,
            'avg_score': avg_score,
            'avg_cpa': avg_cpa,
            'efficiency': efficiency,
            'conversion_periods': conversion_periods,
            'total_periods': len(period_files)
        }

    except Exception as e:
        return {
            'strategy': strategy_name,
            'error': str(e)
        }


def run_comprehensive_test():
    """Test all available strategies with dynamic period discovery"""

    strategies = [
        ('iql_bidding_strategy', 'IqlBiddingStrategy', 'IQL'),
        ('bc_bidding_strategy', 'BcBiddingStrategy', 'BC'),
        ('bcq_bidding_strategy', 'BcqBiddingStrategy', 'BCQ'),
        ('cql_bidding_strategy', 'CqlBiddingStrategy', 'CQL'),
        ('td3_bc_bidding_strategy', 'TD3_BCBiddingStrategy', 'TD3+BC'),
        ('coolpid_v2_bidding_strategy', 'CoolPidV2BiddingStrategy', 'CoolPID-v4.0-FINAL'),
    ]

    # 🆕 ENHANCED: Dynamic period discovery with detailed logging
    traffic_dir = '../data/traffic/'
    period_files = sorted(glob.glob(os.path.join(traffic_dir, 'period-*.csv')))
    num_periods = len(period_files)

    if not period_files:
        print("❌ No period files found in", traffic_dir)
        return

    # Extract period numbers for better logging
    period_numbers = []
    for f in period_files:
        period_name = os.path.basename(f).replace('.csv', '').replace('period-', '')
        try:
            period_numbers.append(int(period_name))
        except ValueError:
            period_numbers.append(period_name)

    period_range = f"period-{min(period_numbers)} to period-{max(period_numbers)}"

    print("🚀 **COMPREHENSIVE STRATEGY TESTING WITH DYNAMIC PERIOD DISCOVERY**")
    print("=" * 90)
    print(f"📊 **DATASET ANALYSIS:**")
    print(f"   • Data directory: {traffic_dir}")
    print(f"   • Total periods found: {num_periods}")
    print(f"   • Period range: {period_range}")
    print(f"   • First 5 periods: {', '.join([f'period-{p}' for p in sorted(period_numbers)[:5]])}")
    if num_periods > 5:
        print(f"   • Last 5 periods: {', '.join([f'period-{p}' for p in sorted(period_numbers)[-5:]])}")
    print(f"🎯 **TESTING {len(strategies)} STRATEGIES ON {num_periods} PERIODS**")
    print("=" * 90)

    all_results = []

    for i, (strategy_module, strategy_class, strategy_name) in enumerate(strategies):
        print(f"🧪 [{i+1}/{len(strategies)}] Testing {strategy_name} on {num_periods} periods...", end=" ")
        result = test_strategy(strategy_module, strategy_class, strategy_name)

        if 'error' in result:
            print(f"❌ Error: {result['error']}")
        else:
            print(f"✅ Rewards: {result['total_reward']:.1f}, Score: {result['avg_score']:.6f}, Success: {result['success_rate']:.1f}%")

        all_results.append(result)

    # Print comprehensive results
    print("\n" + "=" * 100)
    print("📊 **FINAL COMPREHENSIVE COMPARISON**")
    print("=" * 100)

    valid_results = [r for r in all_results if 'error' not in r]
    if not valid_results:
        print("❌ No valid results")
        return

    # Sort by average score (descending)
    valid_results.sort(key=lambda x: x['avg_score'], reverse=True)

    print(f"{'Rank':<4} | {'Strategy':<15} | {'Rewards':<7} | {'Success%':<8} | {'Avg Score':<10} | {'Avg CPA':<10} | {'Efficiency':<10}")
    print("-" * 95)

    for i, result in enumerate(valid_results, 1):
        rank_emoji = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣", "6️⃣", "7️⃣", "8️⃣"][min(i-1, 7)]
        cpa_str = f"{result['avg_cpa']:.2f}" if result['avg_cpa'] < 1e6 else "∞"

        print(f"{rank_emoji} {i:<2} | {result['strategy']:<15} | {result['total_reward']:<7.1f} | "
              f"{result['success_rate']:<8.1f} | {result['avg_score']:<10.6f} | {cpa_str:<10} | {result['efficiency']:<10.6f}")

    # Print detailed analysis
    print(f"\n📈 **DETAILED ANALYSIS:**")
    best = valid_results[0]
    print(f"🏆 **WINNER:** {best['strategy']}")
    print(f"   • Total Rewards: {best['total_reward']:.1f}")
    print(f"   • Success Rate: {best['success_rate']:.1f}% ({best['conversion_periods']}/{best['total_periods']} periods)")
    print(f"   • Average Score: {best['avg_score']:.6f}")
    print(f"   • Cost Efficiency: {best['efficiency']:.6f} rewards per $")

    if len(valid_results) > 1:
        print(f"\n🎯 **PERFORMANCE GAPS:**")
        for i, result in enumerate(valid_results[1:], 2):
            gap = ((best['avg_score'] - result['avg_score']) / best['avg_score']) * 100
            print(f"   • {result['strategy']}: {gap:.1f}% behind leader")


if __name__ == '__main__':
    run_comprehensive_test()
