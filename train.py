from gensim.models import Word2Vec
import jieba
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
#预料预处理
with open("corpus.txt","r",encoding="utf-8") as f:
    lines=f.readline()

sentences = []
for line in lines:
    words=jieba.lcut(line.strip())
    clean_words=[w for w in words if w.strip()]
    if clean_words:
        sentences.append(clean_words)

#word2vec模型训练
model = Word2Vec(
    sentences=sentences,
    vector_size=100,  # 词向量维度
    window=5,         # 上下文窗口大小
    min_count=1       # 最小词频（这里设1，保留所有词）
)

#模型保存
model.save("word2vec.model")  # 保存模型，下次可直接 load

# ====================== 5. 自动从语料库选10个词并可视化 ======================

# 1. 把所有词收集起来
all_words = []
for sent in sentences:
    all_words.extend(sent)

# 2. 去重，得到语料库里所有不重复的词
vocab = list(set(all_words))

# 3. 自动取前10个词（你也可以取随机10个）
target_words = vocab[:30]

# 4. 提取这些词的向量
word_vectors = []
valid_words = []
for word in target_words:
    if word in model.wv:
        word_vectors.append(model.wv[word])
        valid_words.append(word)

# 5. PCA降维到2D
from sklearn.decomposition import PCA
pca = PCA(n_components=2)
result_2d = pca.fit_transform(word_vectors)

# 6. 画图
import matplotlib.pyplot as plt
plt.figure(figsize=(10,6))
plt.scatter(result_2d[:,0], result_2d[:,1])

# 标注词语
for i, word in enumerate(valid_words):
    plt.annotate(word, xy=(result_2d[i,0], result_2d[i,1]))

plt.title("自动从语料库选取的词向量可视化")
plt.show()

