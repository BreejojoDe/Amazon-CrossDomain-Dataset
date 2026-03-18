import json
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from typing import Tuple, List

# -------------------------- 配置项（可根据实际路径修改） --------------------------
TRAIN_SET_PATH = r"D:\Documents\PyCharm\HLLM-Base\data\cross-dataset\cross_map_label_dataset.jsonl"
ANALYSIS_OUTPUT_ROOT = r"D:\Documents\PyCharm\HLLM-Base\data\cross-dataset\confidence_distribution"
STAT_REPORT_PATH = os.path.join(ANALYSIS_OUTPUT_ROOT, "confidence_statistics.txt")
CHART_OUTPUT_DIR = os.path.join(ANALYSIS_OUTPUT_ROOT, "charts")

# 绘图配置（论文级标准）
PLOT_DPI = 300
PLOT_FONT_SIZE = 12
PLOT_FIGSIZE = {
    "combined_dist": (14, 7),  # 三者合并分布对比图
    "boxplot": (12, 6),  # 箱线图对比
    "single_dist": (18, 6)  # 单个分布子图
}
# 颜色配置（区分三个类别，协调美观）
COLORS = {
    "strong_pos": "#E74C3C",  # 强正（红色）
    "weak_pos": "#F39C12",  # 弱正（橙色）
    "weak_neg": "#3498DB"  # 弱负（蓝色）
}
# 标签配置（对应三个类别）
LABELS = {
    "strong_pos": "强正样本（第1位）",
    "weak_pos": "弱正样本（第2位）",
    "weak_neg": "弱负样本（第3位）"
}
# 其他配置
ENCODING = "utf-8"
FLOAT_PRECISION = 6

# -------------------------- 中文显示配置 --------------------------
plt.rcParams["font.sans-serif"] = ["SimHei"]  # 黑体
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题


# -------------------------- 工具函数：加载训练集并提取前三位置信度 --------------------------
def extract_confidence_data(file_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    加载训练集jsonl，提取candidate_confidences前三个元素：
    返回：(强正样本置信度数组, 弱正样本置信度数组, 弱负样本置信度数组)
    """
    strong_pos_confidences = []
    weak_pos_confidences = []
    weak_neg_confidences = []

    # 检查文件是否存在
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"训练集文件不存在：{file_path}")

    print(f"开始加载训练集并提取置信度数据：{file_path}")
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
            candidate_confs = data.get("candidate_confidences", [])
            if not isinstance(candidate_confs, list) or len(candidate_confs) < 3:
                print(f"警告：第{line_num}行候选置信度长度不足3，跳过")
                continue

            # 提取前三个置信度（强正、弱正、弱负）
            try:
                sp_conf = float(candidate_confs[0])
                wp_conf = float(candidate_confs[1])
                wn_conf = float(candidate_confs[2])
            except (ValueError, TypeError):
                print(f"警告：第{line_num}行置信度非有效数值，跳过")
                continue

            # 加入对应列表
            strong_pos_confidences.append(sp_conf)
            weak_pos_confidences.append(wp_conf)
            weak_neg_confidences.append(wn_conf)

            # 进度提示
            if line_num % 5000 == 0:
                print(f"已处理 {line_num} 行数据，当前提取有效样本：{len(strong_pos_confidences)}")

    # 转换为numpy数组（方便后续统计计算）
    strong_pos_arr = np.array(strong_pos_confidences, dtype=np.float64)
    weak_pos_arr = np.array(weak_pos_confidences, dtype=np.float64)
    weak_neg_arr = np.array(weak_neg_confidences, dtype=np.float64)

    print(f"\n置信度数据提取完成！核心统计如下：")
    print(f"  - 强正样本有效数据量：{len(strong_pos_arr)}")
    print(f"  - 弱正样本有效数据量：{len(weak_pos_arr)}")
    print(f"  - 弱负样本有效数据量：{len(weak_neg_arr)}")

    return strong_pos_arr, weak_pos_arr, weak_neg_arr


# -------------------------- 工具函数：生成详细描述性统计报告 --------------------------
def generate_confidence_stat_report(
        strong_pos_arr: np.ndarray,
        weak_pos_arr: np.ndarray,
        weak_neg_arr: np.ndarray
) -> str:
    """
    生成三个置信度分布的详细描述性统计报告，返回格式化字符串
    包含：均值、中位数、标准差、四分位数、偏度、峰度等
    """

    # 辅助函数：计算单组数据的统计量
    def calc_single_group_stats(data: np.ndarray, group_name: str, group_label: str) -> str:
        if len(data) == 0:
            return f"\n=== {group_label} 统计数据 ===\n样本量为0，无有效统计结果\n"

        # 核心统计量计算
        sample_count = len(data)
        mean_val = np.mean(data)
        median_val = np.median(data)
        std_val = np.std(data, ddof=1)  # 样本标准差
        min_val = np.min(data)
        max_val = np.max(data)
        q1_val = np.percentile(data, 25)
        q3_val = np.percentile(data, 75)
        iqr_val = q3_val - q1_val  # 四分位距
        skew_val = stats.skew(data)  # 偏度
        kurt_val = stats.kurtosis(data)  # 峰度（Fisher型）

        # 格式化输出
        stats_str = f"\n=== {group_label} 统计数据 ==="
        stats_str += f"\n样本量：{sample_count:,}"
        stats_str += f"\n均值：{mean_val:.{FLOAT_PRECISION}f}"
        stats_str += f"\n中位数：{median_val:.{FLOAT_PRECISION}f}"
        stats_str += f"\n样本标准差：{std_val:.{FLOAT_PRECISION}f}"
        stats_str += f"\n最小值：{min_val:.{FLOAT_PRECISION}f}"
        stats_str += f"\n最大值：{max_val:.{FLOAT_PRECISION}f}"
        stats_str += f"\n第一四分位数（Q1，25%）：{q1_val:.{FLOAT_PRECISION}f}"
        stats_str += f"\n第三四分位数（Q3，75%）：{q3_val:.{FLOAT_PRECISION}f}"
        stats_str += f"\n四分位距（IQR=Q3-Q1）：{iqr_val:.{FLOAT_PRECISION}f}"
        stats_str += f"\n偏度：{skew_val:.{FLOAT_PRECISION}f}"
        stats_str += f"\n峰度（Fisher）：{kurt_val:.{FLOAT_PRECISION}f}"

        return stats_str

    # 构建完整报告
    total_report = "=" * 80
    total_report += "\n          候选置信度前三位（强正/弱正/弱负）分布统计报告"
    total_report += "\n" + "=" * 80

    # 依次添加三个组的统计数据
    total_report += calc_single_group_stats(strong_pos_arr, "strong_pos", LABELS["strong_pos"])
    total_report += calc_single_group_stats(weak_pos_arr, "weak_pos", LABELS["weak_pos"])
    total_report += calc_single_group_stats(weak_neg_arr, "weak_neg", LABELS["weak_neg"])

    # 添加整体对比总结
    total_report += f"\n\n=== 三组数据整体对比总结 ==="
    total_report += f"\n强正样本均值 > 弱正样本均值：{np.mean(strong_pos_arr) > np.mean(weak_pos_arr)}"
    total_report += f"\n弱正样本均值 > 弱负样本均值：{np.mean(weak_pos_arr) > np.mean(weak_neg_arr)}"
    total_report += f"\n三组数据均值排序：强正（{np.mean(strong_pos_arr):.{FLOAT_PRECISION}f}）> 弱正（{np.mean(weak_pos_arr):.{FLOAT_PRECISION}f}）> 弱负（{np.mean(weak_neg_arr):.{FLOAT_PRECISION}f}）"

    total_report += "\n\n" + "=" * 80
    total_report += "\n统计报告生成完成（论文发表级）"
    total_report += "\n" + "=" * 80

    return total_report


# -------------------------- 工具函数：绘制论文级可视化图表 --------------------------
def plot_confidence_dist_charts(
        strong_pos_arr: np.ndarray,
        weak_pos_arr: np.ndarray,
        weak_neg_arr: np.ndarray
):
    """
    绘制三组置信度分布的可视化图表，包含：
    1.  合并直方图+核密度图（同图对比）
    2.  箱线图（对比离散程度和异常值）
    3.  单个分布子图（各自的直方图+核密度图）
    """
    # 创建图表输出目录
    os.makedirs(CHART_OUTPUT_DIR, exist_ok=True)

    # 整理数据列表（方便批量处理）
    data_list = [strong_pos_arr, weak_pos_arr, weak_neg_arr]
    color_list = [COLORS["strong_pos"], COLORS["weak_pos"], COLORS["weak_neg"]]
    label_list = [LABELS["strong_pos"], LABELS["weak_pos"], LABELS["weak_neg"]]

    # 图1：合并直方图+核密度图（同图对比，最直观）
    fig1, ax1 = plt.subplots(1, 1, figsize=PLOT_FIGSIZE["combined_dist"], dpi=PLOT_DPI)
    for data, color, label in zip(data_list, color_list, label_list):
        # 绘制直方图
        n, bins, patches = ax1.hist(
            data,
            bins=50,
            alpha=0.5,
            color=color,
            edgecolor="black",
            linewidth=0.3,
            label=label,
            density=False  # 显示样本数量，而非概率密度
        )
        # 绘制核密度估计图（标准化，与直方图匹配）
        kde = stats.gaussian_kde(data)
        x_range = np.linspace(data.min(), data.max(), 1000)
        kde_y = kde(x_range) * len(data) * (bins[1] - bins[0])  # 标准化缩放
        ax1.plot(x_range, kde_y, color=color, linewidth=2, alpha=0.8)

    # 设置图1属性
    ax1.set_title("强正/弱正/弱负样本置信度分布对比（直方图+核密度估计）", fontsize=PLOT_FONT_SIZE + 2, pad=20)
    ax1.set_xlabel("置信度值", fontsize=PLOT_FONT_SIZE)
    ax1.set_ylabel("样本数量", fontsize=PLOT_FONT_SIZE)
    ax1.grid(True, alpha=0.3, linestyle="--")
    ax1.legend(fontsize=PLOT_FONT_SIZE)
    # 保存图1
    fig1.savefig(os.path.join(CHART_OUTPUT_DIR, "combined_confidence_distribution.png"), bbox_inches="tight",
                 pad_inches=0.2)
    fig1.savefig(os.path.join(CHART_OUTPUT_DIR, "combined_confidence_distribution.pdf"), bbox_inches="tight",
                 pad_inches=0.2)
    plt.close(fig1)
    print(f"图表1保存完成：合并置信度分布对比")

    # 图2：箱线图（对比离散程度、中位数、异常值）
    fig2, ax2 = plt.subplots(1, 1, figsize=PLOT_FIGSIZE["boxplot"], dpi=PLOT_DPI)
    bp = ax2.boxplot(
        data_list,
        labels=label_list,
        patch_artist=True,
        widths=0.6,
        showmeans=True,  # 显示均值点
        meanprops={"marker": "o", "markerfacecolor": "black", "markersize": 4}
    )
    # 设置箱线图颜色
    for patch, color in zip(bp["boxes"], color_list):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    # 设置图2属性
    ax2.set_title("强正/弱正/弱负样本置信度箱线图对比", fontsize=PLOT_FONT_SIZE + 2, pad=20)
    ax2.set_xlabel("样本类型", fontsize=PLOT_FONT_SIZE)
    ax2.set_ylabel("置信度值", fontsize=PLOT_FONT_SIZE)
    ax2.grid(True, alpha=0.3, linestyle="--", axis="y")
    # 保存图2
    fig2.savefig(os.path.join(CHART_OUTPUT_DIR, "confidence_boxplot.png"), bbox_inches="tight", pad_inches=0.2)
    fig2.savefig(os.path.join(CHART_OUTPUT_DIR, "confidence_boxplot.pdf"), bbox_inches="tight", pad_inches=0.2)
    plt.close(fig2)
    print(f"图表2保存完成：置信度箱线图对比")

    # 图3：单个分布子图（每行3个，详细展示各自分布）
    fig3, (ax3_1, ax3_2, ax3_3) = plt.subplots(1, 3, figsize=PLOT_FIGSIZE["single_dist"], dpi=PLOT_DPI)
    ax_list = [ax3_1, ax3_2, ax3_3]
    for ax, data, color, label in zip(ax_list, data_list, color_list, label_list):
        # 绘制直方图
        n, bins, patches = ax.hist(
            data,
            bins=50,
            alpha=0.7,
            color=color,
            edgecolor="black",
            linewidth=0.3
        )
        # 绘制核密度估计图
        kde = stats.gaussian_kde(data)
        x_range = np.linspace(data.min(), data.max(), 1000)
        kde_y = kde(x_range) * len(data) * (bins[1] - bins[0])
        ax.plot(x_range, kde_y, color="red", linewidth=2, alpha=0.8)
        # 设置子图属性
        ax.set_title(label, fontsize=PLOT_FONT_SIZE)
        ax.set_xlabel("置信度值", fontsize=PLOT_FONT_SIZE - 1)
        ax.set_ylabel("样本数量", fontsize=PLOT_FONT_SIZE - 1)
        ax.grid(True, alpha=0.3, linestyle="--")
    # 调整布局并保存图3
    plt.tight_layout()
    fig3.savefig(os.path.join(CHART_OUTPUT_DIR, "single_confidence_distribution.png"), bbox_inches="tight",
                 pad_inches=0.2)
    fig3.savefig(os.path.join(CHART_OUTPUT_DIR, "single_confidence_distribution.pdf"), bbox_inches="tight",
                 pad_inches=0.2)
    plt.close(fig3)
    print(f"图表3保存完成：单个置信度分布子图")


# -------------------------- 主流程：整合提取、统计、绘图 --------------------------
def main():
    # 步骤1：创建输出根目录
    os.makedirs(ANALYSIS_OUTPUT_ROOT, exist_ok=True)

    # 步骤2：加载并提取置信度数据
    try:
        strong_pos_arr, weak_pos_arr, weak_neg_arr = extract_confidence_data(TRAIN_SET_PATH)
    except Exception as e:
        print(f"数据提取失败，程序终止 | 错误信息：{str(e)}")
        return

    # 步骤3：生成详细统计报告
    stat_report = generate_confidence_stat_report(strong_pos_arr, weak_pos_arr, weak_neg_arr)

    # 步骤4：保存统计报告到文件
    with open(STAT_REPORT_PATH, 'w', encoding=ENCODING) as f:
        f.write(stat_report)
    print(f"\n统计报告已保存：{STAT_REPORT_PATH}")
    print("\n" + "=" * 40 + " 统计报告预览（核心部分） " + "=" * 40)
    print(stat_report[:1500] + "...（完整内容请查看txt文件）")

    # 步骤5：绘制并保存可视化图表
    try:
        plot_confidence_dist_charts(strong_pos_arr, weak_pos_arr, weak_neg_arr)
    except Exception as e:
        print(f"图表绘制失败 | 错误信息：{str(e)}")
        import traceback
        traceback.print_exc()
        return

    # 步骤6：输出完成信息
    print(f"\n所有分析任务完成！")
    print(f"1. 统计报告文件：{STAT_REPORT_PATH}")
    print(f"2. 图表文件目录：{CHART_OUTPUT_DIR}（含png和pdf格式，高清论文级）")
    print(f"3. 已完成：强正/弱正/弱负样本置信度的统计分析和可视化对比")


if __name__ == "__main__":
    main()
