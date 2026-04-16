# 忽略警告
import warnings

warnings.filterwarnings("ignore")

import numpy as np
from gensim.models import KeyedVectors
from sklearn.metrics.pairwise import cosine_similarity
import os
import re


# 过滤乱码，只保留标准中文汉字
def is_zh(char):
    return bool(re.match(r'^[\u4e00-\u9fff]$', char))


# 加载模型：sgns.zhihu.char
def load_my_model(path):
    print(f"正在加载模型：{path}")
    word_dict = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            parts = line.split()
            if len(parts) != 301: continue  # 1个字+300维向量
            char = parts[0]
            vec = np.array(parts[1:], dtype=np.float32)
            word_dict[char] = vec

    model = KeyedVectors(300)
    model.add_vectors(list(word_dict.keys()), list(word_dict.values()))
    print(f"模型加载成功，词表大小：{len(model.key_to_index)}")
    return model


# 生成句子向量（逐字，适配你的模型）
def get_vec(sentence, model):
    chars = [c for c in sentence if c.strip()]
    print(f"\n============================================================\n")
    print(f"句子：\"{sentence}\"")
    print(f"逐字结果：{chars}")

    valid = [c for c in chars if c in model]
    vec = np.mean([model[c] for c in valid], axis=0)

    print(f"向量维度：{vec.shape}")
    print(f"向量摘要 - 均值：{np.mean(vec):.4f}，标准差：{np.std(vec):.4f}")
    print(f"有效字数/总字数：{len(valid)}/{len(chars)}")
    return vec


# 查找相似词（纯中文，无乱码）
def top5(vec, model):
    sims = cosine_similarity(vec.reshape(1, -1), model.vectors)[0]
    idxs = np.argsort(sims)[::-1]
    res = []
    for i in idxs:
        w = model.index_to_key[i]
        if len(w) == 1 and is_zh(w):
            res.append((w, sims[i]))
            if len(res) == 5: break
    return res


# ==================== 主程序 ====================
if __name__ == "__main__":
    # 模型路径
    model_path = "./sgns.sogou.char"
    # 测试句子
    test_sent = "人工智能改变了人们的生活"

    # 运行
    model = load_my_model(model_path)
    vec = get_vec(test_sent, model)

    # 输出相似词
    print("\n与句子向量最相似的词：")
    for w, s in top5(vec, model):
        print(f"{w}：{s:.4f}")

    # 输出向量前10维
    print(f"\n向量前10个维度：")
    print(np.round(vec[:10], 8))