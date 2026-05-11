# AIGC 文本来源模型分类

用字符 n-gram TF-IDF + LinearSVC 判断一段中文文本来自哪个 LLM。

## 安装

```bash
uv pip install pandas scikit-learn matplotlib seaborn joblib
```

## 数据

JSONL，每行一条：

```json
{"id":246,"prompt_id":"p062","prompt":"...","model":"Gemini","text":"..."}
```

| 字段 | 含义 |
|---|---|
| id | 样本编号 |
| prompt_id | prompt 编号，划分数据时按此字段分组 |
| prompt | 提示词原文 |
| model | 来源模型（ChatGPT / Claude / DeepSeek / Gemini） |
| text | 生成文本 |

## 用法

### 数据分析

```bash
python src/analyze_data.py --data data/dataset.jsonl --out outputs
```

### 训练

```bash
# 默认参数
python src/train.py --data data/dataset.jsonl --out outputs --seed 42

# 去格式鲁棒性实验
python src/train.py --data data/dataset.jsonl --out outputs_no_fmt --remove-format
```

可调参数：`--max-features`、`--min-df`、`--ngram-min`、`--ngram-max`、`--C`、`--class-weight`。

### 预测

```bash
# 单条
python src/predict.py --model outputs/model.joblib --text "要识别的文本"

# 批量（含真实标签则自动输出评估图表）
python src/predict.py --model outputs/model.joblib --input data/dataset.jsonl --theme my_test
```

## 输出文件

| 文件 | 内容 |
|---|---|
| `model.joblib` | 训练好的 Pipeline |
| `config.json` | 本次训练的参数 |
| `metrics.json` | valid/test 准确率、F1 |
| `classification_report.txt` | sklearn 分类报告 |
| `confusion_matrix.csv/.png` | 混淆矩阵 |
| `train_data.csv` `valid_data.csv` `test_data.csv` | 划分后的数据 |
| `split_info.json` | 划分统计 |
| `test_predictions.csv` | 测试集每条预测结果 |
| `feature_weights.csv` | 每类权重最高的 n-gram |
| `label_mapping.json` | 标签号与模型名对应 |
| `run_summary.json` | 运行摘要 |

## 方法

TfidfVectorizer(analyzer="char", ngram_range=(2,5), max_features=50000, sublinear_tf=True) + LinearSVC(C=1.0)。按 prompt_id 分组划分 train/valid/test（70/15/15），同一 prompt 的所有回答只出现在一个集合中。
