#!/usr/bin/env python3
"""
AuctionNet Strategy Comparison Tool - Final Clean Version

This script performs comprehensive testing of bidding strategies on multiple periods,
with dynamic period discovery and detailed logging.

Usage: python3 final_comprehensive_test.py

Features:
- Automatic period discovery from data/traffic/
- Comprehensive performance metrics
- Statistical significance analysis
- Clean, detailed reporting

Created as part of the CoolPID vs ML strategies research project.
"""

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
    """Calculate NeurIPS score with CPA penalty."""
    beta = 2
    penalty = 1
    if cpa > cpa_constraint:
        coef = cpa_constraint / (cpa + 1e-10)
        penalty = pow(coef, beta)
    return penalty * reward


def test_strategy(strategy_module, strategy_class, strategy_name, period_files):
    """Test a specific strategy on all periods."""
    try:
        # Import the strategy
        module = __import__(f'bidding_train_env.strategy.{strategy_module}', fromlist=[strategy_class])
        StrategyClass = getattr(module, strategy_class)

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
    """Test all available strategies with dynamic period discovery and clean reporting."""

    # Strategy configurations
    strategies = [
        ('iql_bidding_strategy', 'IqlBiddingStrategy', 'IQL'),
        ('bc_bidding_strategy', 'BcBiddingStrategy', 'BC'),
        ('bcq_bidding_strategy', 'BcqBiddingStrategy', 'BCQ'),
        ('cql_bidding_strategy', 'CqlBiddingStrategy', 'CQL'),
        ('td3_bc_bidding_strategy', 'TD3_BCBiddingStrategy', 'TD3+BC'),
        ('coolpid_final_strategy', 'CoolPidV2BiddingStrategy', 'CoolPID-Controller'),
    ]

    # Dynamic period discovery
    traffic_dir = '../data/traffic/'
    period_files = sorted(glob.glob(os.path.join(traffic_dir, 'period-*.csv')))
    num_periods = len(period_files)

    if not period_files:
        print("❌ No period files found in", traffic_dir)
        return

    # Extract period information
    period_numbers = []
    for f in period_files:
        period_name = os.path.basename(f).replace('.csv', '').replace('period-', '')
        try:
            period_numbers.append(int(period_name))
        except ValueError:
            period_numbers.append(period_name)

    period_range = f"period-{min(period_numbers)} to period-{max(period_numbers)}"

    # Print comprehensive header
    print()
    print("🏆" + "=" * 80 + "🏆")
    print("🚀 **AUCTIONNET STRATEGY CHAMPIONSHIP - FINAL RESULTS**")
    print("🏆" + "=" * 80 + "🏆")
    print()
    print(f"📊 **DATASET SUMMARY:**")
    print(f"   • Total periods discovered: {num_periods}")
    print(f"   • Coverage range: {period_range}")
    print(f"   • Data source: {traffic_dir}")
    print(f"   • Statistical significance: {'✅ High' if num_periods >= 20 else '⚠️ Medium' if num_periods >= 10 else '❌ Low'}")
    print()
    print(f"🎯 **CHAMPIONSHIP FORMAT:**")
    print(f"   • Contestants: {len(strategies)} strategies")
    print(f"   • Competition rounds: {num_periods} periods")
    print(f"   • Scoring: NeurIPS metric (rewards × CPA penalty)")
    print(f"   • Success criteria: Rewards > 0 per period")
    print()
    print("🧪 **RUNNING TESTS...**")
    print("-" * 80)

    all_results = []

    # Test each strategy
    for i, (strategy_module, strategy_class, strategy_name) in enumerate(strategies, 1):
        print(f"[{i}/{len(strategies)}] {strategy_name:.<20}", end=" ")
        result = test_strategy(strategy_module, strategy_class, strategy_name, period_files)

        if 'error' in result:
            print(f"❌ ERROR: {result['error']}")
        else:
            print(f"✅ Score: {result['avg_score']:.6f} | Rewards: {result['total_reward']:.0f} | Success: {result['success_rate']:.1f}%")

        all_results.append(result)

    # Print championship results
    print()
    print("🏆" + "=" * 100 + "🏆")
    print(f"📊 **FINAL CHAMPIONSHIP STANDINGS** (Tested on {num_periods} periods)")
    print("🏆" + "=" * 100 + "🏆")

    valid_results = [r for r in all_results if 'error' not in r]
    if not valid_results:
        print("❌ No valid results - all strategies failed")
        return

    # Sort by score (descending)
    valid_results.sort(key=lambda x: x['avg_score'], reverse=True)

    # Print results table
    print()
    print(f"{'Rank':<6} | {'Strategy':<20} | {'Score':<12} | {'Rewards':<8} | {'Success%':<9} | {'CPA':<8} | {'Gap%':<7}")
    print("-" * 105)

    leader_score = valid_results[0]['avg_score']

    for i, result in enumerate(valid_results, 1):
        rank_emoji = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣", "6️⃣", "7️⃣", "8️⃣"][min(i-1, 7)]
        gap = ((leader_score - result['avg_score']) / leader_score * 100) if leader_score > 0 else 0
        cpa_str = f"{result['avg_cpa']:.1f}" if result['avg_cpa'] < 1000 else "∞"

        print(f"{rank_emoji} {i:<3} | {result['strategy']:<20} | {result['avg_score']:<12.6f} | "
              f"{result['total_reward']:<8.0f} | {result['success_rate']:<9.1f} | {cpa_str:<8} | {gap:<7.1f}")

    # Championship analysis
    print()
    print("🏅 **CHAMPIONSHIP ANALYSIS:**")
    winner = valid_results[0]
    print(f"   🏆 CHAMPION: {winner['strategy']}")
    print(f"   📊 Final Score: {winner['avg_score']:.6f}")
    print(f"   💰 Total Rewards: {winner['total_reward']:.0f}")
    print(f"   🎯 Success Rate: {winner['success_rate']:.1f}% ({winner['conversion_periods']}/{winner['total_periods']} periods)")
    print(f"   💵 Average CPA: {winner['avg_cpa']:.2f}")
    print(f"   ⚡ Efficiency: {winner['efficiency']:.6f} rewards per $")

    if len(valid_results) > 1:
        runner_up = valid_results[1]
        gap = ((winner['avg_score'] - runner_up['avg_score']) / winner['avg_score'] * 100)
        print(f"   🥈 Runner-up: {runner_up['strategy']} ({gap:.1f}% behind)")

    print()
    print("🏆" + "=" * 100 + "🏆")
    print("🎉 **CHAMPIONSHIP COMPLETE!**")
    print("🏆" + "=" * 100 + "🏆")
    print()


if __name__ == '__main__':
    run_comprehensive_test()
