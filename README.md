# Word2Vec 词向量训练与可视化项目

## 项目简介
本项目基于 Python 3.11 环境，使用 `gensim` 库的 Word2Vec 模型，对中文语料进行词向量训练，并通过 PCA 降维实现词向量的可视化展示，完整复现了自然语言处理中词向量训练的全流程。

## 项目结构
word2vec/
├── train.py # 项目主代码：语料预处理、模型训练、可视化                            
├── corpus.txt # 中文训练语料
├── word2vec.model # 训练好的 Word2Vec 模型文件
├── requirement.txt # 项目依赖库列表
└── README.md # 项目说明文档


## 环境要求
- Python 3.11
- Conda 虚拟环境（推荐）

## 快速开始

### 1. 克隆项目
```bash
git clone https://github.com/zhoucheng161/word2vec_project.git
cd word2vec_project
