# Neural LP

## 项目说明

这是Neural LP项目的Python 3.9和TensorFlow 2.8.0版本。原始代码是基于Python 2.7和TensorFlow 1.0.1开发的，现已升级以兼容现代环境。

## 环境要求

- Python 3.9+
- TensorFlow 2.8.0
- NumPy 1.20.0+

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

```bash
cd src
python main.py --datadir ../datasets/family --exps_dir ../experiments
```

## 主要修改

2. 将TensorFlow 1.0.1升级到TensorFlow 2.8.0，使用tf.compat.v1兼容模式
3. 修复了Python 3语法不兼容问题（如xrange、整数除法、lambda函数参数等）
4. 更新了文件操作模式
5. 优化了GPU内存使用设置
6. 添加了更简单的中心控制器

This is the implementation of Neural Logic Programming, proposed in the following paper:

[Differentiable Learning of Logical Rules for Knowledge Base Reasoning](https://arxiv.org/abs/1702.08367).
Fan Yang, Zhilin Yang, William W. Cohen.
NIPS 2017.


## Quick start
The following command starts training a dataset about family relations, and stores the experiment results in the folder `exps/demo/`.

```
python src/main.py --datadir=datasets/family --exps_dir=exps/ --exp_name=demo
```

Wait for around 8 minutes, navigate to `exps/demo/`, there is `rules.txt` that contains learned logical rules. 

## Evaluation
To evaluate the prediction results, follow the steps below. The first two steps is preparation so that we can compute _filtered_ ranks (see [TransE](https://papers.nips.cc/paper/5071-translating-embeddings-for-modeling-multi-relational-data.pdf) for details).

We use the experiment from Quick Start as an example. Change the folder names (datasets/family, exps/dev) for other experiments.
```
. eval/collect_all_facts.sh datasets/family
python eval/get_truths.py datasets/family
python eval/evaluate.py --preds=exps/demo/test_predictions.txt --truths=datasets/family/truths.pckl
```

This project is based on [OriginalRepoName](https://github.com/fanyangxyz/Neural-LP)
by Fan Yang, licensed under the MIT License. We have modified and extended the code.
