import json
import os
import random
from typing import Dict, List, Set, Tuple, Optional
import numpy as np

# -------------------------- 配置项（可根据实验需求修改） --------------------------
# 输入输出文件路径
SIM_LABEL_PATH = r"D:\Documents\PyCharm\HLLM-Base\data\sim_map\sim_label\sim_label_movie_to_books_topk.jsonl"
TEST_SET_OUTPUT_PATH = r"D:\Documents\PyCharm\HLLM-Base\data\cross-dataset\test_set_index.tsv"
TRAIN_SET_OUTPUT_PATH = r"D:\Documents\PyCharm\HLLM-Base\data\cross-dataset\cross_map_label_dataset.jsonl"

# 训练集构建参数（合理默认值，支持后续调参）
STRONG_NEGATIVE_NUM = 0  # 强负样本数量（从全量书籍池随机抽取）
CANDIDATE_BOOK_MIN_LEN = 50  # 要求movie的top_k至少有50个book（保证top1/10/50可用）
RANDOM_SEED = 42  # 随机种子（保证强负样本抽取可复现，毕设/论文必备）

# 其他配置
FLOAT_PRECISION = 4  # 置信度浮点精度
ENCODING = "utf-8"  # 文件编码


# -------------------------- 工具函数：初始化随机种子（保证可复现） --------------------------
def init_random_seed(seed: int = RANDOM_SEED):
    """初始化随机种子，保证强负样本抽取结果可复现"""
    random.seed(seed)
    np.random.seed(seed)


# -------------------------- 工具函数：加载sim_label并提取核心信息 --------------------------
def load_sim_label_data(
        file_path: str
) -> Tuple[List[Tuple[str, str]], Set[str], Dict[str, List[Dict]], Set[str]]:
    """
    加载sim_label.jsonl，提取四类核心信息：
    1.  测试集样本列表：[(movie_id, book_id), ...]（part0：label=1.0且KG=True）
    2.  测试集movie_id集合：用于后续过滤训练集
    3.  全量movie数据映射：{movie_id: top_k_book_list, ...}（保留完整信息）
    4.  全量书籍池：去重所有book_id（用于抽取强负样本）
    """
    test_set_samples = []  # 测试集样本
    test_movie_ids = set()  # 测试集movie_id集合
    movie_full_dict = {}  # 全量movie数据映射
    all_book_ids = set()  # 全量书籍池

    # 检查文件是否存在
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"目标文件不存在：{file_path}")

    print(f"开始加载sim_label数据：{file_path}")
    with open(file_path, 'r', encoding=ENCODING) as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                data = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"警告：第{line_num}行JSON解析失败，跳过 | 错误信息：{str(e)}")
                continue

            # 提取核心字段
            movie_id = data.get("movie_id")
            top_k = data.get("top_k", [])
            if not movie_id or not isinstance(top_k, list):
                print(f"警告：第{line_num}行缺少有效字段，跳过")
                continue

            # 1. 收集全量书籍池（去重）
            for book in top_k:
                book_id = book.get("book_id")
                if book_id:
                    all_book_ids.add(book_id)

            # 2. 提取测试集样本（part0：label=1.0 且 KG=True）
            current_test_books = []
            for book in top_k:
                book_id = book.get("book_id")
                label = book.get("label", 0.0)
                kg_flag = book.get("KG", False)

                if not book_id:
                    continue

                # 判断是否为part0测试样本
                if abs(label - 1.0) < 1e-6 and kg_flag is True:
                    current_test_books.append(book_id)
                    test_set_samples.append((movie_id, book_id))

            # 3. 记录测试集movie_id（只要有一个测试样本，整个movie排除出训练集）
            if len(current_test_books) > 0:
                test_movie_ids.add(movie_id)

            # 4. 保存全量movie数据映射
            movie_full_dict[movie_id] = top_k

            # 进度提示
            if line_num % 5000 == 0:
                print(f"已处理 {line_num} 行数据")

    print(f"\nsim_label数据加载完成！")
    print(f"  - 测试集样本总数：{len(test_set_samples)}")
    print(f"  - 需过滤的测试集movie数量：{len(test_movie_ids)}")
    print(f"  - 全量有效movie数量：{len(movie_full_dict)}")
    print(f"  - 全量书籍池大小（去重）：{len(all_book_ids)}")

    return test_set_samples, test_movie_ids, movie_full_dict, all_book_ids


# -------------------------- 工具函数：保存测试集索引文件 --------------------------
def save_test_set(test_set_samples: List[Tuple[str, str]], output_path: str):
    """保存测试集索引文件，每行格式：movie_id,book_id"""
    # 创建输出目录
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)

    # 写入文件（tsv格式，也可改为csv，用逗号分隔）
    with open(output_path, 'w', encoding=ENCODING) as f:
        # 可选：写入表头（若需要）
        # f.write("movie_id,book_id\n")
        for movie_id, book_id in test_set_samples:
            f.write(f"{movie_id},{book_id}\n")

    print(f"测试集文件保存完成：{output_path}")
    print(f"  - 测试集样本数：{len(test_set_samples)}")


# -------------------------- 核心函数：处理单个movie，构建训练候选样本 --------------------------
def build_train_sample(
        movie_id: str,
        top_k: List[Dict],
        all_book_ids: Set[str],
        strong_negative_num: int = STRONG_NEGATIVE_NUM
) -> Tuple[Optional[List[str]], Optional[List[float]]]:
    """
    处理单个movie，构建符合要求的训练候选样本列表
    返回：(候选书籍id列表, 对应置信度列表)，无效时返回(None, None)
    """
    # 步骤1：校验top_k长度（至少需要50个book，才能满足top1/10/50的要求）
    top_k_len = len(top_k)
    if top_k_len < CANDIDATE_BOOK_MIN_LEN:
        print(f"警告：movie_id={movie_id}的top_k长度为{top_k_len}，不足{CANDIDATE_BOOK_MIN_LEN}，跳过")
        return None, None

    # 步骤2：提取当前movie的top50 book_id集合（用于过滤强负样本）
    current_movie_top50_book_ids = set()
    current_movie_top50_labels = {}
    for idx, book in enumerate(top_k[:50]):
        book_id = book.get("book_id")
        label = book.get("label", 0.0)
        if book_id:
            current_movie_top50_book_ids.add(book_id)
            current_movie_top50_labels[book_id] = round(label, FLOAT_PRECISION)

    # 步骤3：提取强正样本（排名第1，索引0）
    strong_pos_book = top_k[0]
    strong_pos_book_id = strong_pos_book.get("book_id")
    strong_pos_label = round(strong_pos_book.get("label", 0.0), FLOAT_PRECISION)
    if not strong_pos_book_id:
        return None, None

    # 步骤4：提取边缘样本
    # 4.1 弱正样本（优先：非强正的KG关联项；否则：排名第10，索引9）
    weak_pos_book_id = None
    weak_pos_label = None

    # 先查找非强正的KG关联项（遍历top50，排除索引0）
    for idx, book in enumerate(top_k[:50]):
        if idx == 0:  # 排除强正样本（排名第1）
            continue
        book_id = book.get("book_id")
        kg_flag = book.get("KG", False)
        label = book.get("label", 0.0)
        if book_id and kg_flag is True:
            weak_pos_book_id = book_id
            weak_pos_label = round(label, FLOAT_PRECISION)
            break  # 找到第一个即停止，保证优先级

    # 若未找到符合条件的KG关联项，选择排名第10（索引9）
    if weak_pos_book_id is None:
        weak_pos_book = top_k[9]
        weak_pos_book_id = weak_pos_book.get("book_id")
        weak_pos_label = round(weak_pos_book.get("label", 0.0), FLOAT_PRECISION)

    # 4.2 弱负样本（固定排名第50，索引49）
    weak_neg_book = top_k[49]
    weak_neg_book_id = weak_neg_book.get("book_id")
    weak_neg_label = round(weak_neg_book.get("label", 0.0), FLOAT_PRECISION)

    # 校验边缘样本book_id有效性
    if not (weak_pos_book_id and weak_neg_book_id):
        print(f"警告：movie_id={movie_id}的边缘样本book_id无效，跳过")
        return None, None

    # 步骤5：提取强负样本（从全量书籍池随机抽取，不在当前movie的top50内，label=0.0）
    # 5.1 筛选可用强负样本池（全量书籍 - 当前movie top50）
    available_strong_negative_books = list(all_book_ids - current_movie_top50_book_ids)
    if len(available_strong_negative_books) < strong_negative_num:
        print(f"警告：movie_id={movie_id}的可用强负样本不足{strong_negative_num}，跳过")
        return None, None

    # 5.2 随机抽取指定数量的强负样本
    strong_negative_book_ids = random.sample(available_strong_negative_books, strong_negative_num)
    strong_negative_labels = [0.0 for _ in range(strong_negative_num)]  # 强负样本label固定为0

    # 步骤6：组装训练候选样本（有序集合：强正→弱正→弱负→强负）
    candidate_book_ids = [
        strong_pos_book_id,
        weak_pos_book_id,
        weak_neg_book_id,
        *strong_negative_book_ids
    ]
    candidate_labels = [
        strong_pos_label,
        weak_pos_label,
        weak_neg_label,
        *strong_negative_labels
    ]

    # 步骤7：校验候选样本有效性
    if len(candidate_book_ids) != len(candidate_labels) or len(candidate_book_ids) == 0:
        return None, None

    return candidate_book_ids, candidate_labels


# -------------------------- 主流程：构建测试集和训练集 --------------------------
def main():
    # 步骤1：初始化随机种子（保证可复现）
    init_random_seed()

    # 步骤2：加载sim_label数据，提取核心信息
    try:
        test_set_samples, test_movie_ids, movie_full_dict, all_book_ids = load_sim_label_data(SIM_LABEL_PATH)
    except Exception as e:
        print(f"数据加载失败，程序终止 | 错误信息：{str(e)}")
        return

    # 步骤3：保存测试集索引文件
    try:
        save_test_set(test_set_samples, TEST_SET_OUTPUT_PATH)
    except Exception as e:
        print(f"测试集保存失败，程序终止 | 错误信息：{str(e)}")
        return

    # 步骤4：构建训练集（过滤测试集movie，逐个处理有效movie）
    # 创建训练集输出目录
    train_output_dir = os.path.dirname(TRAIN_SET_OUTPUT_PATH)
    os.makedirs(train_output_dir, exist_ok=True)

    print(f"\n开始构建训练集...")
    processed_train_movie_count = 0  # 有效训练movie计数
    invalid_movie_count = 0  # 无效movie计数

    with open(TRAIN_SET_OUTPUT_PATH, 'w', encoding=ENCODING) as f_train:
        # 遍历全量movie，过滤测试集movie
        for movie_id, top_k in movie_full_dict.items():
            # 跳过测试集movie
            if movie_id in test_movie_ids:
                continue

            # 构建单个movie的训练样本
            candidate_book_ids, candidate_labels = build_train_sample(
                movie_id=movie_id,
                top_k=top_k,
                all_book_ids=all_book_ids,
                strong_negative_num=STRONG_NEGATIVE_NUM
            )

            # 跳过无效样本
            if candidate_book_ids is None or candidate_labels is None:
                invalid_movie_count += 1
                continue

            # 步骤5：整理训练集输出格式（每行：movie_id，候选书籍id集合，对应置信度集合）
            train_sample = {
                "movie_id": movie_id,
                "candidate_book_ids": candidate_book_ids,
                "candidate_confidences": candidate_labels
            }

            # 写入训练集文件（jsonl格式，逐行写入）
            json.dump(train_sample, f_train, ensure_ascii=False)
            f_train.write('\n')

            # 进度提示与计数
            processed_train_movie_count += 1
            if processed_train_movie_count % 500 == 0:
                print(f"已处理有效训练movie：{processed_train_movie_count} | 无效movie：{invalid_movie_count}")

    # 步骤6：输出训练集构建完成信息
    print(f"\n训练集构建完成！")
    print(f"  - 训练集文件路径：{TRAIN_SET_OUTPUT_PATH}")
    print(f"  - 有效训练movie数量：{processed_train_movie_count}")
    print(f"  - 无效movie数量（过滤/格式错误）：{invalid_movie_count}")
    print(f"  - 每个训练样本候选书籍数量：{3 + STRONG_NEGATIVE_NUM}（1强正+2边缘+{STRONG_NEGATIVE_NUM}强负）")
    print(f"  - 训练集格式：movie_id + 候选书籍id有序集合 + 候选置信度有序集合")


if __name__ == "__main__":
    main()
