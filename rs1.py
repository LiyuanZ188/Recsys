import argparse
import sys
import pandas as pd
import numpy as np
from surprise import SVD, Dataset, Reader

class HybridRecommender:
    def __init__(self, train_data_path='train_data.csv', full_data_path='final_data.csv'):
        # 加载训练数据
        self.train_data = pd.read_csv(train_data_path)
        # 加载完整数据集（用于构建候选池并获取所有电影信息）
        self.full_data = pd.read_csv(full_data_path)
        # 电影类型特征列
        self.genres = ['Action', 'Adventure', 'Animation', "Children's", 'Comedy', 'Crime',
                       'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror', 'Mystery',
                       'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western']
        # 训练协同过滤模型（SVD）
        self._train_model()
        # 预计算训练数据中的基于内容的特征（用户电影类型偏好等）
        self._precompute_features()
        # 预计算完整数据集的内容特征（用于对所有候选电影评分）
        self._precompute_full_features()

    def _train_model(self):
        """在训练评分数据上训练SVD模型。"""
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(self.train_data[['UserID', 'MovieID', 'Rating']], reader)
        trainset = data.build_full_trainset()
        self.model = SVD(n_factors=120, n_epochs=30, lr_all=0.005, reg_all=0.005, random_state=42)
        self.model.fit(trainset)
        self.trainset = trainset
        self.global_mean = trainset.global_mean  # 全局平均评分，用于冷启动的回退方案

    def _precompute_features(self):
        """从训练集计算电影的内容特征和全局偏好。"""
        # 每部电影的电影类型存在性（如果电影属于该类型则为1；使用max聚合，因为每个条目是独热编码）
        self.movie_features = self.train_data.groupby('MovieID')[self.genres].max()
        # 全局平均电影类型分布
        self.global_genre_mean = self.train_data[self.genres].mean()
        # 电影标题映射
        self.movie_titles = self.train_data.drop_duplicates('MovieID').set_index('MovieID')['Title']
        # 用户职业对应的平均喜好电影类型分布（用于冷启动）
        self.occupation_profiles = self.train_data.groupby('Occupation')[self.genres].mean()
        # 计算每部电影的流行度百分位数（用于新颖性调整）
        movie_counts = self.train_data['MovieID'].value_counts()  # 每部电影在训练集中获得的评分数量
        pop_rank = movie_counts.rank(method='dense', pct=True)    # 按流行度对电影进行排名（0到1之间的百分位）
        # 将PopPercentile与movie_features索引对齐，对于训练集中没有的电影填充0
        pop_percentile = pop_rank.reindex(self.movie_features.index).fillna(0)
        self.movie_features['PopPercentile'] = pop_percentile

    def _precompute_full_features(self):
        """计算完整数据集中所有电影的内容特征（用于候选生成）。"""
        # 类似于movie_features，但应用于完整数据集
        self.full_movie_features = self.full_data.groupby('MovieID')[self.genres].max()
        # 所有电影的标题（包括只存在于完整数据集/测试集中的电影）
        self.full_movie_titles = self.full_data.drop_duplicates('MovieID').set_index('MovieID')['Title']
        # 如果有新的电影（存在于完整数据集中但不在训练集中）缺少PopPercentile，则赋值为0（默认不流行）
        if 'PopPercentile' in self.movie_features.columns:
            self.full_movie_features['PopPercentile'] = 0.0
            self.full_movie_features.loc[self.movie_features.index, 'PopPercentile'] = self.movie_features['PopPercentile']

    def get_movie_scores(self, user_id, cf_weight=0.7, scale=8, shift_mode='user_positive'):
        """
        为给定用户计算所有候选电影的混合推荐评分。
        返回一个字典 {MovieID: score}。
        """
        user_data = self.train_data[self.train_data['UserID'] == user_id]
        if user_data.empty:
            raise ValueError(f"User {user_id} not found in training data.")

        # 根据用户历史评分数量动态调整协同过滤和内容评分的权重
        num_ratings = len(user_data)
        if num_ratings < 5:
            cf_weight = 0.5  # 如果评分数量少于5，则更多依赖内容评分
        elif num_ratings < 15:
            cf_weight = 0.6  # 如果评分数量少于15，则适度混合

        # 使用用户平均评分作为阈值，确定正反馈和负反馈集合
        user_avg = user_data['Rating'].mean()
        # 评分大于或等于平均值的视为正反馈（用户喜欢或典型评分），低于平均值的视为负反馈
        pos_data = user_data[user_data['Rating'] >= user_avg]
        neg_data = user_data[user_data['Rating'] < user_avg]

        # 计算电影类型偏好权重：
        # 正反馈：按评分加权（评分越高，对应电影类型信号越强）
        pos_genre_weights = pos_data[self.genres].mul(pos_data['Rating'], axis=0).mean()
        # 负反馈：按评分低程度加权（5 - Rating），以强调非常低的评分
        neg_genre_weights = neg_data[self.genres].mul((5 - neg_data['Rating']), axis=0).mean()
        # 电影类型权重 = 正反馈影响减去放大的负反馈影响（不喜欢的电影类型乘以1.5）
        genre_weights = (pos_genre_weights - 1.5 * neg_genre_weights).fillna(0)
        # 如果没有正反馈（例如，所有评分都相等或都很低），则pos_genre_weights为NaN，使用fillna将其设为0。

        # 对电影类型权重进行归一化，同时保留负值
        max_w = genre_weights.max()
        min_w = genre_weights.min()
        if (max_w - min_w) > 1e-6:
            abs_max = max(abs(max_w), abs(min_w))
            genre_weights = genre_weights / abs_max
        genre_weights = genre_weights.fillna(0)

        # 确定候选电影（所有用户在训练集中未看过的电影）
        watched_movie_ids = user_data['MovieID'].unique()
        candidates = self.full_movie_features[~self.full_movie_features.index.isin(watched_movie_ids)]

        # 计算候选电影的基于内容的评分：
        # 如果shift_mode为'user_positive'且用户有正反馈电影，则将逻辑函数的中点移动到用户平均正反馈内容评分
        if shift_mode == 'user_positive' and not pos_data.empty:
            pos_movie_ids = pos_data['MovieID'].unique()
            # 获取正反馈电影的电影类型
            pos_features = self.full_movie_features.loc[self.full_movie_features.index.intersection(pos_movie_ids)]
            # 正反馈电影的平均内容评分（与用户电影类型权重的点积）
            if not pos_features.empty:
                pos_content_scores = pos_features[self.genres].dot(genre_weights)
                shift = pos_content_scores.mean()
            else:
                shift = candidates[self.genres].dot(genre_weights).mean()
        else:
            # 默认的移位值：所有候选电影的平均内容评分
            shift = candidates[self.genres].dot(genre_weights).mean()

        # 逻辑映射：原始内容点积映射到预测评分范围[1,5]
        content_scores_raw = candidates[self.genres].dot(genre_weights)
        content_scores = 1 + 4 / (1 + np.exp(-scale * (content_scores_raw - shift)))
        # content_scores是一个以MovieID为索引的Pandas序列。

        # 候选电影的协同过滤评分（SVD预测）:
        cf_scores = {}
        for mid in candidates.index:
            try:
                # 使用训练好的SVD模型预测用户对电影的评分
                cf_pred = self.model.predict(user_id, mid).est
            except Exception:
                # 冷启动电影：如果电影不在SVD训练集中，使用回退方案：
                # 如果电影属于用户喜欢的电影类型，则使用该电影类型的用户平均评分；否则使用全局平均评分。
                movie_genres = candidates.loc[mid, self.genres]
                dominant_genre = movie_genres.idxmax() if movie_genres.max() > 0 else None
                if dominant_genre and not pos_data.empty:
                    genre_avg = pos_data[pos_data[dominant_genre] == 1]['Rating'].mean()
                    cf_pred = genre_avg if not np.isnan(genre_avg) else self.global_mean
                else:
                    cf_pred = self.global_mean
            cf_scores[mid] = cf_pred
        cf_series = pd.Series(cf_scores)

        # 对协同过滤评分和内容评分进行归一化到[1,5]范围（针对每个用户候选集使用最小-最大归一化）
        if cf_series.max() - cf_series.min() > 1e-6:
            cf_norm = (cf_series - cf_series.min()) / (cf_series.max() - cf_series.min()) * 4 + 1
        else:
            cf_norm = pd.Series(3.0, index=cf_series.index)  # 如果没有差异，则所有电影评分设为中性评分3
        if content_scores.max() - content_scores.min() > 1e-6:
            content_norm = (content_scores - content_scores.min()) / (content_scores.max() - content_scores.min()) * 4 + 1
        else:
            content_norm = pd.Series(3.0, index=content_scores.index)

        # 最终混合评分：协同过滤评分与内容评分的加权和（使用动态cf_weight）
        final_scores = cf_weight * cf_norm + (1 - cf_weight) * content_norm

        # 应用小幅的流行度惩罚以提高新颖性（稍微惩罚流行电影）
        if 'PopPercentile' in candidates.columns:
            pop_penalty = candidates['PopPercentile'] * 0.15  # 惩罚力度比之前稍高
            final_scores = final_scores - pop_penalty.reindex(final_scores.index).fillna(0)
        # 这会稍微降低非常流行的电影评分，从而提高新颖性。

        return final_scores.to_dict()

    def hybrid_recommend(self, user_id, top_n=10, cf_weight=0.7, scale=8, shift_mode='user_positive'):
        """
        使用混合评分为用户获取Top-N推荐电影。
        返回一个包含 (MovieID, score, Title) 的元组列表。
        """
        # 获取所有候选电影的评分
        scores = self.get_movie_scores(user_id, cf_weight=cf_weight, scale=scale, shift_mode=shift_mode)
        # 按评分降序排序，并取前N个电影
        sorted_scores = sorted(scores.items(), key=lambda x: -x[1])[:top_n]
        recommendations = []
        for mid, score in sorted_scores:
            title = self.full_movie_titles.get(mid, "Unknown Title")
            recommendations.append((mid, score, title))
        return recommendations

    def cold_start_recommend(self, gender=None, age_group=None, occupation=None,
                              liked_movie_ids=None, preferred_genres=None, top_n=10):
        """
        使用人口统计信息和内容偏好为新用户（或无用户ID）推荐Top-N电影。
        返回一个包含 (MovieID, score, Title) 的元组列表。
        """
        # 从所有训练数据开始，用于人口统计的基础，获取RS1的基础冷启动推荐
        matched = self.train_data.copy()
        filters = []
        if gender is not None:
            filters.append(matched['Gender'] == gender)
        if age_group is not None:
            filters.append(matched['AgeGroup'] == age_group)
        if filters:
            matched = matched[np.logical_and.reduce(filters)]
        # 基础偏好：将目标子群体的平均电影类型偏好与全局平均偏好混合
        if matched.empty:
            pref = self.global_genre_mean.copy()
        else:
            pref = matched[self.genres].mean() * 0.6 + self.global_genre_mean * 0.4
        # 如果提供了职业，则结合该职业的平均偏好
        if occupation is not None and occupation in self.occupation_profiles.index:
            pref = 0.6 * pref + 0.4 * self.occupation_profiles.loc[occupation]
        # 如果提供了具体喜欢的电影，则将这些电影的类型信息纳入偏好
        if liked_movie_ids:
            liked_genres = self.movie_features.loc[
                [mid for mid in liked_movie_ids if mid in self.movie_features.index], self.genres
            ].mean()
            pref = 0.6 * pref + 0.4 * liked_genres
        # 如果明确指定了偏好电影类型，则直接提升这些类型的权重
        if preferred_genres:
            genre_boost = pd.Series(0, index=self.genres)
            for g in preferred_genres:
                if g in genre_boost.index:
                    genre_boost[g] = 1
            pref = 0.5 * pref + 0.5 * genre_boost
        pref = pref.fillna(self.global_genre_mean)  # 使用全局平均值填充缺失值

        # 通过点积计算每部电影与偏好画像的匹配程度
        content_scores = self.movie_features[self.genres].dot(pref)
        # 对冷启动内容评分进行逻辑缩放
        content_scores = 1 + 4 / (1 + np.exp(-(content_scores * 2 - 3.5) / 2.0))

        # 与流行度混合，以避免仅推荐非常小众的电影给新用户
        pop_scores = 0.5 + 0.5 * self.movie_features['PopPercentile']
        final_scores = 0.6 * content_scores + 0.4 * pop_scores

        # 获取Top-N电影推荐
        top_indices = final_scores.nlargest(top_n).index
        results = []
        for mid in top_indices:
            title = self.movie_titles.get(mid, "Unknown Title")
            results.append((mid, final_scores[mid], title))
        return results


def main():
    parser = argparse.ArgumentParser(description='Optimized Hybrid Recommender System (RS1)')
    parser.add_argument('--user_id', type=int, help='Target user ID for personalized recommendation')
    parser.add_argument('--gender', type=int, choices=[0, 1], help='Gender (0=female, 1=male, used for cold start)')
    parser.add_argument('--age_group', type=str,
                        choices=['<18', '18-24', '25-34', '35-44', '45-54', '55-64', '65+'],
                        help="Age group for cold start (choices: '<18', '18-24', '25-34', '35-44', '45-54', '55-64', '65+')")
    parser.add_argument('--occupation', type=int, help='Occupation code (0-20, used for cold start)')
    parser.add_argument('--liked_movies', type=int, nargs='+',
                        help='List of movie IDs that the user likes (for cold start profile)')
    parser.add_argument('--preferred_genres', type=str, nargs='+',
                        help='List of preferred movie genres (for cold start)')
    parser.add_argument('--top_n', type=int, default=10, help='Number of recommendations to output')
    args = parser.parse_args()

    recommender = HybridRecommender()
    try:
        if args.user_id is not None:
            # 为现有用户生成个性化推荐
            try:
                print(f"Generating hybrid recommendations for user_id={args.user_id}...")
                recs = recommender.hybrid_recommend(args.user_id, top_n=args.top_n)
            except ValueError as e:
                # 用户不在训练数据中，回退到冷启动推荐
                print(f"\n{e}\nFalling back to cold-start recommendations...\n")
                recs = recommender.cold_start_recommend(
                    gender=args.gender, age_group=args.age_group, occupation=args.occupation,
                    liked_movie_ids=args.liked_movies, preferred_genres=args.preferred_genres, top_n=args.top_n
                )
        else:
            # 未提供用户ID：生成通用或基于条件的冷启动推荐
            print("Generating cold-start recommendations (no specific user)...")
            recs = recommender.cold_start_recommend(
                gender=args.gender, age_group=args.age_group, occupation=args.occupation,
                liked_movie_ids=args.liked_movies, preferred_genres=args.preferred_genres, top_n=args.top_n
            )
        # 输出推荐结果
        print(f"\nTop {args.top_n} Recommendations:")
        for idx, (mid, score, title) in enumerate(recs, start=1):
            print(f"{idx}. {title}  (MovieID: {mid}) | Score: {score:.2f}")
    except Exception as e:
        print(f"\nError: {e}")
        print("Ensure that the input parameters are correct and data files are accessible.")
        sys.exit(1)

if __name__ == '__main__':
    main()









