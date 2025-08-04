import argparse
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from torch_geometric.data import HeteroData
from torch_geometric.nn import GATv2Conv
import torch.nn.functional as F
from torch_geometric.utils import negative_sampling

from rs1 import HybridRecommender


genres = ['Action', 'Adventure', 'Animation', "Children's", 'Comedy', 'Crime',
          'Documentary', 'Drama', 'Fantasy', 'Film-Noir', 'Horror', 'Mystery',
          'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western']

class KnowledgeAwareGAT(torch.nn.Module):
    def __init__(self, num_features, num_relations):
        super().__init__()
        # 基于电影-类型图的两层GATv2模型。
        # 第一层GAT: 输入通道=num_features，输出通道=64，4个头（输出维度=64*4=256），使用边特征。
        self.movie_conv1 = GATv2Conv(num_features, 64, heads=4, edge_dim=96, concat=True)
        # 第二层GAT: 输入通道=256，输出通道=96（电影嵌入96维），单头（不拼接）
        self.movie_conv2 = GATv2Conv(64 * 4, 96, edge_dim=96, concat=False)
        # 关系类型嵌入（例如，主类型与次类型）— 96维
        self.relation_emb = torch.nn.Embedding(num_relations, 96)
        # 电影类型节点嵌入（为类型节点提供初始表示）— 96维
        self.genre_emb = torch.nn.Embedding(len(genres), 96)

    def forward(self, data):
        # 在电影-类型异构图上进行GAT消息传递
        # 电影到类型关系的边索引和类型：
        edge_index = data['movie', 'belongs_to', 'genre'].edge_index
        edge_types = data['movie', 'belongs_to', 'genre'].edge_type
        # 获取每条边的关系嵌入，在注意力机制中使用。
        edge_attr = self.relation_emb(edge_types)
        # 第一层GAT：从电影节点传递到连接的类型节点
        x_movie = F.leaky_relu(self.movie_conv1(data['movie'].x, edge_index, edge_attr=edge_attr))
        x_movie = F.dropout(x_movie, p=0.3, training=self.training)
        # 第二层GAT：再次传递以优化电影嵌入
        x_movie = self.movie_conv2(x_movie, edge_index, edge_attr=edge_attr)
        # 电影类型节点嵌入
        x_genre = self.genre_emb(data['genre'].node_id)
        return {'movie': x_movie, 'genre': x_genre}

def build_knowledge_graph(train_df):
    """
    从训练数据构建电影和电影类型的异构图。
    返回 (HeteroData图, MovieID到索引的映射)。
    """
    # 'movies' DataFrame中的每一行：一个唯一的电影及其电影类型指示标志（0/1）。
    movies = train_df[['MovieID'] + genres].drop_duplicates()
    data = HeteroData()
    # 创建电影节点
    movie_ids = movies['MovieID'].values
    data['movie'].num_nodes = len(movie_ids)
    # 使用训练数据中的独热编码电影类型向量作为电影节点的初始特征。
    data['movie'].x = torch.tensor(movies[genres].values, dtype=torch.float)
    # 从MovieID到图中节点索引的映射
    movie_mapping = {mid: idx for idx, mid in enumerate(movie_ids)}
    # 创建电影类型节点
    data['genre'].num_nodes = len(genres)
    data['genre'].node_id = torch.arange(len(genres))
    genre_mapping = {g: i for i, g in enumerate(genres)}
    # 创建边：每个电影节点连接到其对应的电影类型。
    edge_index = []
    edge_type = []
    for _, row in movies.iterrows():
        movie_idx = movie_mapping[row['MovieID']]
        # 确定电影的主要类型（第一个标记为1的类型）
        true_genres = [g for g in genres if row[g] == 1]
        if not true_genres:
            continue
        main_genre = true_genres[0]
        # 为主要电影类型添加边（关系类型0）
        edge_index.append([movie_idx, genre_mapping[main_genre]])
        edge_type.append(0)
        # 为次要电影类型添加边（关系类型1）
        for g in true_genres[1:]:
            edge_index.append([movie_idx, genre_mapping[g]])
            edge_type.append(1)
    # 将边列表转换为torch张量
    if edge_index:
        data['movie', 'belongs_to', 'genre'].edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        data['movie', 'belongs_to', 'genre'].edge_type = torch.tensor(edge_type, dtype=torch.long)
    else:
        # 如果没有边（如果数据中包含电影类型），则初始化空张量
        data['movie', 'belongs_to', 'genre'].edge_index = torch.empty((2, 0), dtype=torch.long)
        data['movie', 'belongs_to', 'genre'].edge_type = torch.empty((0,), dtype=torch.long)
    return data, movie_mapping

def train_kg_model(model, data, epochs=80):
    """
    使用边缘排名损失训练电影-类型关系的知识图谱GAT模型。
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    # 训练
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        # 在整个图上前向传播以获得电影和类型嵌入
        embeddings = model(data)  # 返回 {'movie': movie_node_emb, 'genre': genre_node_emb}
        # 图中所有真实边（电影到类型的配对）
        pos_edge_index = data['movie', 'belongs_to', 'genre'].edge_index
        # 计算真实边的评分（电影和类型嵌入的点积）
        src_movies = embeddings['movie'][pos_edge_index[0]]
        dst_genres = embeddings['genre'][pos_edge_index[1]]
        pos_scores = (src_movies * dst_genres).sum(dim=1)
        # 生成数量相等的负边（图中不存在的随机电影-类型配对）
        neg_edge_index = negative_sampling(
            pos_edge_index,
            num_neg_samples=pos_edge_index.size(1),
            num_nodes=(data['movie'].num_nodes, data['genre'].num_nodes)
        )
        neg_movies = embeddings['movie'][neg_edge_index[0]]
        neg_genres = embeddings['genre'][neg_edge_index[1]]
        neg_scores = (neg_movies * neg_genres).sum(dim=1)
        # 边缘排名损失：正边的评分应至少比负边高margin值
        loss = F.margin_ranking_loss(pos_scores, neg_scores, torch.ones_like(pos_scores), margin=0.5)
        loss.backward()
        optimizer.step()
    return model

class AdvancedRecommender:
    def __init__(self):
        # 初始化基础混合推荐器（RS1），用于基线协同过滤和内容评分
        self.hybrid = HybridRecommender()
        # 加载一个句子转换模型，用于电影标题嵌入
        self.text_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        # 从训练数据构建知识图谱并训练GAT模型
        self.kg_data, self.movie_mapping = build_knowledge_graph(self.hybrid.train_data)
        self.kg_model = KnowledgeAwareGAT(num_features=len(genres), num_relations=2)
        train_kg_model(self.kg_model, self.kg_data, epochs=80)
        # 从训练好的知识图谱模型中获取电影嵌入
        self.kg_model.eval()
        with torch.no_grad():
            kg_out = self.kg_model(self.kg_data)
            # kg_out['movie']的形状为 [电影数量, 96]
            self.kg_embeddings = kg_out['movie'].detach().cpu().numpy()
        # 计算知识图谱中所有电影的标题文本嵌入
        movie_ids_list = list(self.movie_mapping.keys())
        titles = self.hybrid.train_data.drop_duplicates('MovieID').set_index('MovieID').loc[movie_ids_list]['Title'].tolist()
        text_emb_tensor = self.text_model.encode(titles, convert_to_tensor=True)
        text_emb_tensor = text_emb_tensor.cpu()
        self.text_embeddings = text_emb_tensor.numpy()
        # self.text_embeddings中的每个索引i对应movie_ids_list[i]（与kg_embeddings的索引映射相同）
        # 存储电影元数据（例如，标题），用于输出或后续分析
        self.movie_metadata = self.hybrid.train_data[['MovieID', 'Title']].drop_duplicates().set_index('MovieID')

    def get_movie_scores(self, user_id, kg_weight=0.25, text_weight=0.15, top_k=100):
        """
        通过对Top候选电影重新排序，为给定用户计算所有候选电影的推荐评分。
        组合：
        - 来自RS1的基础混合评分（协同过滤 + 内容）
        - 知识图谱嵌入相似度（余弦相似度）评分
        - 标题文本嵌入相似度（余弦相似度）评分
        返回一个字典 {MovieID: combined_score}，针对Top候选电影。
        """
        # 获取所有候选电影的基础混合评分（RS1已排除用户已看电影）
        base_scores = self.hybrid.get_movie_scores(user_id)
        # 从训练数据中获取用户的评分历史
        user_data = self.hybrid.train_data[self.hybrid.train_data['UserID'] == user_id]
        if user_data.empty:
            # 如果该用户没有训练数据，则抛出异常（冷启动用户需另行处理）
            raise ValueError(f"User {user_id} has no training data (cold-start).")
        # 识别正反馈电影（评分大于等于用户平均评分的电影）
        user_avg = user_data['Rating'].mean()
        pos_rated = user_data[user_data['Rating'] >= user_avg]
        if pos_rated.empty:
            pos_rated = user_data  # 如果没有高于平均评分的电影，则使用所有评分电影作为用户画像
        # 在知识图谱嵌入空间和文本嵌入空间中构建初始用户画像向量
        sum_kg = np.zeros(self.kg_embeddings.shape[1], dtype=float)    # 知识图谱嵌入的求和（96维）
        sum_text = np.zeros(self.text_embeddings.shape[1], dtype=float)  # 文本嵌入的求和（384维）
        total_weight = 0.0
        liked_items = []  # 存储（kg向量, 文本向量, 评分），用于注意力机制
        for _, row in pos_rated.iterrows():
            mid = row['MovieID']; rating = row['Rating']
            if mid in self.movie_mapping:
                idx = self.movie_mapping[mid]
                # 将加权后的电影嵌入加入用户画像（按评分加权）
                sum_kg += self.kg_embeddings[idx] * rating
                sum_text += self.text_embeddings[idx] * rating
                total_weight += rating
                # 存储用于注意力权重的电影嵌入
                liked_items.append((self.kg_embeddings[idx], self.text_embeddings[idx], rating))
        if total_weight == 0:
            # 如果无法构建用户画像，则返回基础评分
            return base_scores
        # 计算每个空间中初始的用户平均嵌入
        user_kg_profile = sum_kg / total_weight
        user_text_profile = sum_text / total_weight
        # 将用户画像向量归一化为单位长度，以便计算余弦相似度
        kg_norm = np.linalg.norm(user_kg_profile)
        if kg_norm > 1e-6:
            user_kg_profile = user_kg_profile / kg_norm
        text_norm = np.linalg.norm(user_text_profile)
        if text_norm > 1e-6:
            user_text_profile = user_text_profile / text_norm
        # ** 注意力机制 **：通过聚焦于重要的喜欢电影来调整用户画像。
        # 根据每个喜欢电影与初始用户画像的相似度计算注意力权重。
        att_weights_kg = []
        att_weights_text = []
        for kg_vec, text_vec, rating in liked_items:
            # 对电影嵌入进行归一化以计算相似度
            norm_kg = np.linalg.norm(kg_vec)
            norm_text = np.linalg.norm(text_vec)
            if norm_kg > 1e-6:
                kg_vec_norm = kg_vec / norm_kg
            else:
                kg_vec_norm = kg_vec
            if norm_text > 1e-6:
                text_vec_norm = text_vec / norm_text
            else:
                text_vec_norm = text_vec
            # 用户画像与该喜欢电影之间的余弦相似度
            cos_kg_item = float(np.dot(user_kg_profile, kg_vec_norm))
            cos_text_item = float(np.dot(user_text_profile, text_vec_norm))
            # 计算基于注意力机制的该电影权重
            # 我们将原始评分作为基础权重，并通过exp(余弦相似度)进行放大。
            att_w_kg = rating * np.exp(cos_kg_item)
            att_w_text = rating * np.exp(cos_text_item)
            att_weights_kg.append(att_w_kg)
            att_weights_text.append(att_w_text)
        # 使用注意力权重重新计算用户画像，即喜欢电影嵌入的加权平均
        if sum(att_weights_kg) > 1e-6:
            user_kg_profile = np.sum([w * vec for w, (vec, _, _) in zip(att_weights_kg, liked_items)], axis=0) / sum(att_weights_kg)
        if sum(att_weights_text) > 1e-6:
            user_text_profile = np.sum([w * vec for w, (_, vec, _) in zip(att_weights_text, liked_items)], axis=0) / sum(att_weights_text)
        # 在注意力调整后再次归一化用户画像
        kg_norm = np.linalg.norm(user_kg_profile)
        if kg_norm > 1e-6:
            user_kg_profile = user_kg_profile / kg_norm
        text_norm = np.linalg.norm(user_text_profile)
        if text_norm > 1e-6:
            user_text_profile = user_text_profile / text_norm
        # 仅对基础推荐器的Top-K候选电影进行详细重新排序
        sorted_candidates = sorted(base_scores.items(), key=lambda x: -x[1])
        top_candidates = sorted_candidates[:top_k] if len(sorted_candidates) > top_k else sorted_candidates
        new_scores = {}
        for mid, base_score in top_candidates:
            if mid in self.movie_mapping:
                idx = self.movie_mapping[mid]
                # 获取电影在知识图谱和文本空间中的嵌入
                movie_kg_vec = self.kg_embeddings[idx]
                movie_text_vec = self.text_embeddings[idx]
                # 对电影向量归一化以计算余弦相似度
                mkg_norm = np.linalg.norm(movie_kg_vec)
                if mkg_norm > 1e-6:
                    movie_kg_vec = movie_kg_vec / mkg_norm
                mtext_norm = np.linalg.norm(movie_text_vec)
                if mtext_norm > 1e-6:
                    movie_text_vec = movie_text_vec / mtext_norm
                # 用户画像与该电影之间的余弦相似度（范围 -1 到 1）
                cos_kg = float(np.dot(user_kg_profile, movie_kg_vec))
                cos_text = float(np.dot(user_text_profile, movie_text_vec))
                # 将余弦相似度映射到 [1, 5] 评分范围（cos=-1 映射为1, cos=0 映射为3, cos=+1 映射为5）
                kg_score = (cos_kg + 1) / 2 * 4 + 1
                text_score = (cos_text + 1) / 2 * 4 + 1
                # 使用指定权重将基础评分与知识图谱和文本评分进行组合
                combined_score = (1 - kg_weight - text_weight) * base_score + kg_weight * kg_score + text_weight * text_score
                new_scores[mid] = combined_score
            else:
                # 如果该电影没有知识图谱/文本嵌入，则仅使用基础评分
                new_scores[mid] = base_score
        # 对组合评分应用小幅流行度惩罚，以保持新颖性优势（稍微惩罚非常流行的电影
        if 'PopPercentile' in self.hybrid.full_movie_features.columns:
            for mid, score in new_scores.items():
                pop_pct = self.hybrid.full_movie_features.loc[mid, 'PopPercentile'] if mid in self.hybrid.full_movie_features.index else 0.0
                new_scores[mid] = score - 0.05 * pop_pct
        return new_scores

    def cold_start_recommend(self, gender=None, age_group=None, occupation=None,
                              liked_movie_ids=None, preferred_genres=None, top_n=10):
        """
        使用人口统计信息和内容偏好为新用户（无历史评分）推荐Top-N电影。
        返回一个包含 (MovieID, score, Title) 的元组列表。
        """
        # 从RS1的混合推荐器获取基础冷启动推荐
        recs = self.hybrid.cold_start_recommend(
            gender=gender, age_group=age_group, occupation=occupation,
            liked_movie_ids=liked_movie_ids, preferred_genres=preferred_genres, top_n=top_n
        )
        return recs


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Optimized Advanced Recommender System (RS2)')
    parser.add_argument('--user_id', type=int, help='User ID for personalized recommendation')
    parser.add_argument('--gender', type=int, choices=[0, 1], help='Gender (0=female, 1=male, used for cold start)')
    parser.add_argument('--age_group', type=str, help="Age group for cold start (e.g., '18-24')")
    parser.add_argument('--occupation', type=int, help='Occupation code for cold start')
    parser.add_argument('--liked_movies', type=int, nargs='+', help='List of liked movie IDs for cold start')
    parser.add_argument('--preferred_genres', type=str, nargs='+', help='List of preferred movie genres for cold start')
    parser.add_argument('--top_n', type=int, default=10, help='Number of recommendations to output (default: 10)')
    args = parser.parse_args()

    rs2 = AdvancedRecommender()
    N = args.top_n
    if args.user_id is not None:
        print(f"Generating hybrid recommendations for user_id={args.user_id}...")
        scores = rs2.get_movie_scores(args.user_id)
        top_recs = sorted(scores.items(), key=lambda x: -x[1])[:N]
        print(f"\nTop {N} Recommendations:")
        for idx, (mid, score) in enumerate(top_recs, start=1):
            title = rs2.hybrid.full_movie_titles.get(mid, "Unknown Title")
            print(f"{idx}. {title}  (MovieID: {mid}) | Score: {score:.2f}")
    else:
        print("Generating cold-start recommendations (no specific user)...")
        recs = rs2.cold_start_recommend(
            gender=args.gender, age_group=args.age_group, occupation=args.occupation,
            liked_movie_ids=args.liked_movies, preferred_genres=args.preferred_genres, top_n=N
        )
        print(f"\nTop {N} Recommendations:")
        for idx, (mid, score, title) in enumerate(recs, start=1):
            print(f"{idx}. {title}  (MovieID: {mid}) | Score: {score:.2f}")










