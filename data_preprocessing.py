import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedShuffleSplit

# 1. 数据读取与合并
ratings = pd.read_csv('ratings.dat', sep='::', engine='python',
                      names=['UserID', 'MovieID', 'Rating', 'Timestamp'])
users = pd.read_csv('users.dat', sep='::', engine='python',
                    names=['UserID', 'Gender', 'Age', 'Occupation', 'ZipCode'])
movies = pd.read_csv('movies.dat', sep='::', engine='python',
                     names=['MovieID', 'Title', 'Genres'], encoding='latin1')

# 2. 数据清洗
movies.drop_duplicates(subset='MovieID', inplace=True)
merged_df = pd.merge(pd.merge(ratings, users, on='UserID'), movies, on='MovieID')
merged_df = merged_df.drop(columns=['ZipCode']).dropna()

# 3. 特征工程
merged_df = pd.concat([merged_df, merged_df['Genres'].str.get_dummies(sep='|')], axis=1)
merged_df['Timestamp'] = pd.to_datetime(merged_df['Timestamp'], unit='s')
merged_df['TimeWindow'] = merged_df['Timestamp'].dt.to_period('Q').astype(str)

# 4. 严格数据抽样
filtered_df = merged_df[
    merged_df['UserID'].isin(merged_df['UserID'].value_counts()[lambda x: x >= 20].index) &
    merged_df['MovieID'].isin(merged_df['MovieID'].value_counts()[lambda x: x >= 20].index)
]

def sample_with_min_per_user(df, total_sample, min_per_user, random_state=42):
    """
    对于每个用户，先随机抽取至少 min_per_user 条记录，然后从剩余记录中随机抽取剩余的样本，
    以确保总样本数达到 total_sample 且每个用户至少保留 min_per_user 条记录。
    """
    # 对每个用户，抽取必选的 min_per_user 记录
    mandatory = df.groupby('UserID', group_keys=False).apply(
        lambda x: x.sample(n=min_per_user, random_state=random_state) if len(x) >= min_per_user else x
    )
    # 剩余数据，排除已抽取的必选记录
    remaining_df = df.drop(mandatory.index)
    remaining_needed = total_sample - len(mandatory)
    if remaining_needed > 0:
        additional = remaining_df.sample(n=remaining_needed, random_state=random_state)
        result = pd.concat([mandatory, additional])
    else:
        # 如果必选记录已经超过 total_sample，则随机抽取 total_sample 条记录
        result = mandatory.sample(n=total_sample, random_state=random_state)
    return result

try:
    sampled_df = sample_with_min_per_user(filtered_df, 100_000, 16, random_state=42)
except ValueError:
    sampled_df = filtered_df.sample(n=len(filtered_df), random_state=42)

# 5. 特征编码
sampled_df['Gender'] = sampled_df['Gender'].map({'M': 1, 'F': 0})
age_bins = [0, 18, 25, 35, 45, 50, 56, 100]
sampled_df['AgeGroup'] = pd.cut(sampled_df['Age'], bins=age_bins,
                                labels=['<18', '18-24', '25-34', '35-44', '45-49', '50-55', '56+'])
# 检查并展示抽样数据的统计信息
print("Sampled Data Statistics:")
print("========================")
print(f"Total Records Sampled: {len(sampled_df)}")

# 用户数量统计
user_count = sampled_df['UserID'].nunique()
print(f"Unique Users: {user_count}")

# 电影数量统计
movie_count = sampled_df['MovieID'].nunique()
print(f"Unique Movies: {movie_count}")

# 每位用户最少交互次数统计
min_interactions_per_user = sampled_df.groupby('UserID').size().min()
print(f"Minimum interactions per user: {min_interactions_per_user}")

# 每位用户平均交互次数统计
avg_interactions_per_user = sampled_df.groupby('UserID').size().mean()
print(f"Average interactions per user: {avg_interactions_per_user:.2f}")

# 显示前5名用户的交互次数示例
print("\nInteractions per user (top 5):")
print(sampled_df['UserID'].value_counts().head())

# 显示前5部电影的交互次数示例
print("\nInteractions per movie (top 5):")
print(sampled_df['MovieID'].value_counts().head())


sampled_df.to_csv('final_data.csv', index=False)

# 6. 数据集分割
def split_train_test(df, test_size=0.2):
    """增强版数据集分割"""
    # 过滤至少2次交互的用户
    user_counts = df['UserID'].value_counts()
    valid_users = user_counts[user_counts >= 2].index
    df = df[df['UserID'].isin(valid_users)]

    # 分层抽样
    split = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
    for train_idx, test_idx in split.split(df, df['UserID']):
        train_df = df.iloc[train_idx]
        test_df = df.iloc[test_idx]

    # 处理新电影问题
    test_movies = test_df['MovieID'].unique()
    train_movies = train_df['MovieID'].unique()  # Fixed: use train_df here.
    new_movies = set(test_movies) - set(train_movies)

    if new_movies:
        move_mask = test_df['MovieID'].isin(new_movies)
        train_df = pd.concat([train_df, test_df[move_mask]])
        test_df = test_df[~move_mask]

    return train_df, test_df

# 执行分割
train_df, test_df = split_train_test(sampled_df)

# 7. 数据保存
train_df.to_csv('train_data.csv', index=False)
test_df.to_csv('test_data.csv', index=False)

# 8. 可视化（仅使用训练集）
def save_plots(df):
    # 评分分布
    plt.figure(figsize=(10, 6))
    sns.countplot(x='Rating', data=df)
    plt.title('Training Set Rating Distribution')
    plt.savefig('train_rating_dist.jpg', bbox_inches='tight')
    plt.close()

    # 年龄分布
    plt.figure(figsize=(8, 8))
    df['AgeGroup'].value_counts().plot.pie(autopct='%1.1f%%')
    plt.title('Training Set Age Distribution')
    plt.savefig('train_age_dist.jpg', bbox_inches='tight')
    plt.close()

    # 电影类型热度
    genres = [col for col in df.columns if col in [
        'Action', 'Adventure', 'Animation', "Children's", 'Comedy',
        'Crime', 'Documentary', 'Drama', 'Fantasy', 'Film-Noir',
        'Horror', 'Mystery', 'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western'
    ]]
    genre_counts = df[genres].sum().sort_values(ascending=False)
    plt.figure(figsize=(12, 6))
    sns.barplot(x=genre_counts.values, y=genre_counts.index)
    plt.title('Training Set Genre Popularity')
    plt.savefig('train_genre_popularity.jpg', bbox_inches='tight')
    plt.close()

save_plots(train_df)



