import argparse
import pandas as pd
import numpy as np
from sklearn.metrics import ndcg_score
from tqdm import tqdm
from rs1 import HybridRecommender
from rs2 import AdvancedRecommender


def novelty_at_n(recommended_ids, pop_counts, total_users):
    """计算 Novelty@N，即推荐项的平均自信息（惊奇度）。"""
    novelty = 0.0
    for mid in recommended_ids:
        # 根据训练数据的流行度，计算电影被随机用户看到的概率
        freq = pop_counts.get(mid, 0)
        if freq == 0 or total_users == 0:
            continue
        prob = freq / total_users
        novelty += -np.log2(prob)
    return novelty / len(recommended_ids) if recommended_ids else 0.0


def compute_ndcg(y_true, y_score, k):
    # y_true 和 y_score 应为形状为 (1, k) 的二维数组
    return ndcg_score(y_true, y_score, k=k)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="使用 NDCG@N 和 Novelty@N 在测试数据上评估 HybridRecommender (RS1) 和 AdvancedRecommender (RS2)"
    )
    parser.add_argument('--N', type=int, default=10,
                        help='评估指标的 Top-N 值（默认：10）')
    args = parser.parse_args()
    N = args.N

    # 加载测试数据并过滤相关电影（仅考虑评分>=4的电影）
    test_df = pd.read_csv('test_data.csv')
    test_df_relevant = test_df[test_df['Rating'] >= 4]
    test_users = test_df_relevant.groupby('UserID')['MovieID'].apply(list).to_dict()

    # 加载训练数据以计算电影流行度，用于新颖性计算
    train_df = pd.read_csv('train_data.csv')
    pop_counts = train_df['MovieID'].value_counts().to_dict()
    total_users = train_df['UserID'].nunique()

    # 初始化两个推荐系统
    rs1 = HybridRecommender()
    rs2 = AdvancedRecommender()

    total_ndcg_rs1 = total_ndcg_rs2 = 0.0
    total_novelty_rs1 = total_novelty_rs2 = 0.0
    user_count = 0

    # 对测试集中的每个用户进行评估（仅将评分>=4的电影视为相关）
    for user_id, relevant_items in tqdm(test_users.items(), desc="Evaluating Users"):
        try:
            # 从每个系统获取 Top-N 推荐电影
            recs_rs1 = rs1.hybrid_recommend(user_id, top_n=N)
            # 对于 AdvancedRecommender，get_movie_scores 返回一个字典；排序并选择 Top-N
            recs_rs2 = sorted(rs2.get_movie_scores(user_id).items(), key=lambda x: -x[1])[:N]
        except Exception as e:
            continue  # 如果发生任何错误，则跳过该用户

        # 如果推荐数量不足，则跳过该用户
        if len(recs_rs1) < N or len(recs_rs2) < N:
            continue

        # 对于 HybridRecommender，推荐结果为 (MovieID, score, title)
        y_score_rs1 = np.array([[rating for mid, rating, title in recs_rs1]])
        y_true_rs1 = np.array([[1 if mid in relevant_items else 0 for mid, rating, title in recs_rs1]])
        # 对于 AdvancedRecommender，推荐结果为 (MovieID, score)
        y_score_rs2 = np.array([[rating for mid, rating in recs_rs2]])
        y_true_rs2 = np.array([[1 if mid in relevant_items else 0 for mid, rating in recs_rs2]])

        # 将所有NaN值替换为0，以避免在 ndcg_score 中出错
        y_score_rs1 = np.nan_to_num(y_score_rs1, nan=0.0)
        y_score_rs2 = np.nan_to_num(y_score_rs2, nan=0.0)

        ndcg_rs1 = compute_ndcg(y_true_rs1, y_score_rs1, k=N)
        ndcg_rs2 = compute_ndcg(y_true_rs2, y_score_rs2, k=N)
        total_ndcg_rs1 += ndcg_rs1
        total_ndcg_rs2 += ndcg_rs2

        rec_ids_rs1 = [mid for mid, rating, title in recs_rs1]
        rec_ids_rs2 = [mid for mid, rating in recs_rs2]
        novelty_rs1 = novelty_at_n(rec_ids_rs1, pop_counts, total_users)
        novelty_rs2 = novelty_at_n(rec_ids_rs2, pop_counts, total_users)
        total_novelty_rs1 += novelty_rs1
        total_novelty_rs2 += novelty_rs2

        user_count += 1

    avg_ndcg_rs1 = total_ndcg_rs1 / user_count if user_count else 0.0
    avg_ndcg_rs2 = total_ndcg_rs2 / user_count if user_count else 0.0
    avg_novelty_rs1 = total_novelty_rs1 / user_count if user_count else 0.0
    avg_novelty_rs2 = total_novelty_rs2 / user_count if user_count else 0.0

    # 输出比较结果
    print(f"Evaluation Results (Top-{N} recommendations):")
    print(f"NDCG@{N} - RS1 (HybridRecommender): {avg_ndcg_rs1:.4f}, RS2 (AdvancedRecommender): {avg_ndcg_rs2:.4f}")
    print(f"Novelty@{N} - RS1 (HybridRecommender): {avg_novelty_rs1:.4f}, RS2 (AdvancedRecommender): {avg_novelty_rs2:.4f}")





