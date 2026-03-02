# -*- coding: utf-8 -*-
"""
Created on Sun Dec 14 10:46:58 2025

@author: 徐逸东
"""

import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from itertools import combinations
from matplotlib.colors import LinearSegmentedColormap
def find_min_zero_cover_exact(difference_matrix):
    """
    找到覆盖所有0的最小行和列索引集合（精确算法）
    参数:difference_matrix: 9x9 numpy矩阵，元素为0-5的整数
    返回:(rows, columns): 行索引列表和列索引列表
    """
    # 找到所有0的位置
    zero_positions = np.argwhere(difference_matrix == 0)
    
    if len(zero_positions) == 0:
        return [], []
    
    # 将位置转换为元组集合
    zero_set = set(map(tuple, zero_positions))
    
    # 最佳解
    best_rows = []
    best_cols = []
    best_size = float('inf')
    
    # 枚举所有可能的行和列组合
    # 由于总索引数不超过9+9=18，可以遍历所有可能的大小
    all_rows = list(range(9))
    all_cols = list(range(9))
    
    # 首先尝试单独使用行或列
    for size in range(1, 10):  # 最大可能使用9行或9列
        found_solution = False
        
        # 只选行
        for rows_combo in combinations(all_rows, size):
            # 检查这些行是否覆盖所有0
            covered = all((r in rows_combo) for r, c in zero_set)
            if covered:
                best_rows = list(rows_combo)
                best_cols = []
                best_size = size
                found_solution = True
                break
        
        if found_solution:
            break
        
        # 只选列
        for cols_combo in combinations(all_cols, size):
            # 检查这些列是否覆盖所有0
            covered = all((c in cols_combo) for r, c in zero_set)
            if covered:
                best_rows = []
                best_cols = list(cols_combo)
                best_size = size
                found_solution = True
                break
        
        if found_solution:
            break
    
    # 现在尝试混合行和列的组合
    # 对于总大小为k的组合，尝试i行+(k-i)列
    for total_size in range(2, best_size):  # 只尝试比当前最优小的组合
        if total_size >= best_size:
            continue
            
        for num_rows in range(1, min(total_size, 9) + 1):
            num_cols = total_size - num_rows
            if num_cols > 9:
                continue
                
            # 枚举行组合
            for rows_combo in combinations(all_rows, num_rows):
                # 计算这些行未覆盖的0
                covered_by_rows = {(r, c) for r, c in zero_set if r in rows_combo}
                uncovered = zero_set - covered_by_rows
                
                if not uncovered:  # 行已经覆盖所有0
                    if total_size < best_size:
                        best_rows = list(rows_combo)
                        best_cols = []
                        best_size = total_size
                    continue
                
                # 需要列来覆盖剩余的0
                # 找出需要覆盖的列
                required_cols = {c for r, c in uncovered}
                
                # 尝试列的组合
                for cols_combo in combinations(all_cols, num_cols):
                    # 检查这些列是否能覆盖剩余的0
                    if all(c in cols_combo for _, c in uncovered):
                        if total_size < best_size:
                            best_rows = list(rows_combo)
                            best_cols = list(cols_combo)
                            best_size = total_size
    
    return best_rows, best_cols

def find_perfect_matching(difference_matrix):
    """
    在9x9矩阵中找到完美匹配（9个行列不重复的0位置）
    
    参数:
        difference_matrix: 9x9 numpy矩阵
        
    返回:
        list: 包含9个(r,c)元组的列表，表示完美匹配的位置
              如果不存在完美匹配，返回空列表
    """
    # 创建邻接矩阵（二分图）
    n = 9
    # 邻接矩阵：adj[i][j] = True 表示行i和列j之间有边（即matrix[i][j] == 0）
    adj = [[False] * n for _ in range(n)]
    
    for i in range(n):
        for j in range(n):
            if difference_matrix[i, j] == 0:
                adj[i][j] = True
    
    # 使用匈牙利算法寻找完美匹配
    match_col = [-1] * n  # 记录每行匹配的列，-1表示未匹配
    match_row = [-1] * n  # 记录每列匹配的行，-1表示未匹配
    
    def dfs(row, visited_cols):
        """DFS寻找增广路径"""
        for col in range(n):
            if adj[row][col] and not visited_cols[col]:
                visited_cols[col] = True
                
                # 如果列col未匹配，或者能为col当前匹配的行找到新的匹配
                if match_row[col] == -1 or dfs(match_row[col], visited_cols):
                    match_col[row] = col
                    match_row[col] = row
                    return True
        return False
    
    # 尝试为每一行寻找匹配
    for row in range(n):
        visited_cols = [False] * n
        dfs(row, visited_cols)
    
    # 检查是否找到了完美匹配
    perfect_match = []
    for row in range(n):
        col = match_col[row]
        if col != -1 and adj[row][col]:
            perfect_match.append((row, col))
    
    # 如果找到了9个匹配，返回结果
    if len(perfect_match) == 9:
        return perfect_match
    
    # 如果匈牙利算法没有找到完美匹配，尝试更暴力的方法
    # 使用回溯算法
    return find_perfect_matching_backtrack(difference_matrix)


def find_perfect_matching_backtrack(difference_matrix):
    """
    使用回溯算法寻找完美匹配
    """
    n = 9
    # 预处理：获取每行可能的列
    row_options = []
    for i in range(n):
        options = [j for j in range(n) if difference_matrix[i, j] == 0]
        row_options.append(options)
    
    # 按可选列数排序，优先处理可选列少的行（剪枝策略）
    sorted_rows = sorted(range(n), key=lambda x: len(row_options[x]))
    
    # 回溯搜索
    matched_cols = [False] * n  # 列是否已匹配
    result = [-1] * n  # 每行匹配的列
    
    def backtrack(idx):
        """回溯函数，idx表示当前处理第几个行（按排序后的顺序）"""
        if idx == n:
            return True  # 找到完美匹配
        
        row = sorted_rows[idx]
        for col in row_options[row]:
            if not matched_cols[col]:
                # 尝试匹配
                matched_cols[col] = True
                result[row] = col
                
                if backtrack(idx + 1):
                    return True
                
                # 回溯
                matched_cols[col] = False
                result[row] = -1
        
        return False
    
    # 执行回溯
    if backtrack(0):
        # 构建结果列表
        perfect_match = [(i, result[i]) for i in range(n) if result[i] != -1]
        return perfect_match
    
    return []  # 没有找到完美匹配

def draw_picture():
    # 创建图形窗口
    fig = plt.figure(figsize=(15, 6))
    # 2. & 3. 可视化二部图
    ax1 = fig.add_subplot(121)
    # 创建二部图
    G = nx.Graph()

    # 添加节点
    # 左部节点：A0-A8
    left_nodes = [f'A{i}' for i in range(9)]
    # 右部节点：B0-B8
    right_nodes = [f'B{i}' for i in range(9)]

    G.add_nodes_from(left_nodes, bipartite=0)
    G.add_nodes_from(right_nodes, bipartite=1)

    # 添加边，权值为矩阵对应值
    for i in range(9):
        for j in range(9):
            weight = matrix[i, j]
            if weight > 0:  # 只添加权值大于0的边
                G.add_edge(f'A{i}', f'B{j}', weight=weight)

    # 设置节点位置
    pos = {}
    # 左部节点放在x=0的位置，y值均匀分布
    for i, node in enumerate(left_nodes):
        pos[node] = (0, i)
    # 右部节点放在x=1的位置，y值均匀分布
    for i, node in enumerate(right_nodes):
        pos[node] = (1, i)

    # 绘制节点
    nx.draw_networkx_nodes(G, pos, nodelist=left_nodes, node_color='lightblue', 
                           node_size=500, ax=ax1, label='Left Part')
    nx.draw_networkx_nodes(G, pos, nodelist=right_nodes, node_color='lightgreen', 
                           node_size=500, ax=ax1, label='Right Part')

    # 绘制边，根据权值设置颜色和宽度
    edges = G.edges()
    weights = [G[u][v]['weight'] for u, v in edges]
    edge_colors = [cmap(w/5) for w in weights]  # 归一化到[0,1]范围
    edge_widths = [w * 0.5 for w in weights]  # 宽度与权值成正比

    nx.draw_networkx_edges(G, pos, edgelist=edges, edge_color=edge_colors, 
                           width=edge_widths, ax=ax1)

    # 绘制节点标签
    nx.draw_networkx_labels(G, pos, ax=ax1, font_size=10)

    # 设置图形属性
    ax1.set_title('Weighted Bipartite Graph\n(Edge darkness = weight)', fontsize=14)
    ax1.set_xlim(-0.2, 1.2)
    ax1.set_ylim(-1, 9)
    ax1.axis('off')
    ax1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.05), ncol=2)

    # 4. 可视化9x9矩阵的热图
    ax2 = fig.add_subplot(122)

    # 创建热图
    im = ax2.imshow(difference_matrix, cmap=cmap, vmin=0, vmax=5, aspect='auto')

    # 添加网格线
    ax2.set_xticks(np.arange(-0.5, 9, 1), minor=True)
    ax2.set_yticks(np.arange(-0.5, 9, 1), minor=True)
    ax2.grid(which='minor', color='gray', linestyle='-', linewidth=0.5)

    # 设置坐标轴标签
    if picture_number %2 == 0:
        ax2.set_xticks(np.arange(9))
        ax2.set_yticks(np.arange(9))
        ax2.set_xticklabels([f'B{i}:[{coverage_B[i]}]' for i in range(9)])
        ax2.set_yticklabels([f'A{i}:[{coverage_A[i]}]' for i in range(9)])
    else:
        ax2.set_xticks(np.arange(9))
        ax2.set_yticks(np.arange(9))
        temp_set = []
        for i in range(9):
            if i in find_row:
                temp_set.append(f'A{i}:[{coverage_A[i]}]')
            else:
                temp_set.append(f'A{i}:[{coverage_A[i]}-{epsilon}]')
        ax2.set_yticklabels(temp_set)
        temp_set = []
        for i in range(9):
            if i in find_col:
                temp_set.append(f'B{i}:[{coverage_B[i]}+{epsilon}]')
            else:
                temp_set.append(f'B{i}:[{coverage_B[i]}]')
        ax2.set_xticklabels(temp_set)

    # 在格子中显示数值
    for i in range(9):
        for j in range(9):
            color = 'white' if difference_matrix[i, j] > 2.5 else 'black'  # 根据背景色调整文字颜色
            ax2.text(j, i, f"{coverage_A[i] + coverage_B[j]}-{matrix[i,j]}", ha='center', va='center', 
                    color=color, fontweight='bold')
    
    #如果是奇数步，添加红色线段
    if picture_number %2 == 1:
        for element in find_row:
            ax2.axhline(y=element, color='red', linestyle='--', linewidth=2, alpha=0.8)
        for element in find_col:
            ax2.axvline(x=element, color='red', linestyle='--', linewidth=2, alpha=0.8)
    
    #如果结束，画出最大匹配
    if finish == 1:
        for element in perfect_matches:
            # 画红色圆圈（注意坐标：列索引，行索引）
            ax2.scatter(element[1], element[0], s=300, facecolors='none', edgecolors='red', linewidth=3, marker='o', zorder=10, label='A0-B0')
    
    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax2, orientation='vertical', shrink=0.8)
    cbar.set_label('Weight Value', rotation=270, labelpad=15)

    ax2.set_title(f'Difference Matrix Heatmap\n upper bound of max profit = {upper_bound_of_max_profit}', fontsize=14)
    ax2.set_xlabel('Right Part Nodes (B0-B8)')
    ax2.set_ylabel('Left Part Nodes (A0-A8)')

    # 调整布局并显示
    plt.tight_layout()
    plt.show()
    

# 1. 生成9x9矩阵，0占多数
np.random.seed(1958)  # 设置随机种子以便复现
matrix = np.random.choice([0, 1, 2, 3, 4, 5], size=(9, 9), p=[0.66, 0.08, 0.08, 0.08, 0.05, 0.05])
# 创建自定义颜色映射（白色表示0，深色表示高权重）
colors = ['white', (0.8,1,0.8), (0.8,1,0.5), 'gold', (1,0.7,0.3), (1,0.5,0)]
cmap = LinearSegmentedColormap.from_list('custom_cmap', colors, N=256)
# 创建覆盖矩阵
coverage_A = [5 for i in range(9)]
coverage_B = [0 for i in range(9)]
#计算差额矩阵
difference_matrix = [[coverage_A[i] + coverage_B[j] - matrix[i,j] for i in range(9)] for j in range(9)]
difference_matrix = np.array(difference_matrix).T
#定义匹配值
match_value = 0
#定义图片格式
picture_number = 0
#判断是否计算结束
finish = 0
while match_value < 9:
    upper_bound_of_max_profit = sum(coverage_A)+sum(coverage_B)
    draw_picture()
    picture_number += 1
    find_row , find_col = find_min_zero_cover_exact(difference_matrix)
    not_find_row = []
    not_find_col = []
    for i in range(9):
        if i not in find_row:
            not_find_row.append(i)
        if i not in find_col:
            not_find_col.append(i)
    match_value = len(find_row)+len(find_col)
    #计算调整的幅度epsilon
    if match_value < 9:
        epsilon = 10
        for i in not_find_row:
            for j in not_find_col:
                epsilon = min(epsilon,difference_matrix[i,j])
        draw_picture()
        picture_number += 1
        #修改覆盖矩阵
        for i in not_find_row:
            coverage_A[i] -= epsilon
        for i in find_col:
            coverage_B[i] += epsilon
        difference_matrix = [[coverage_A[i] + coverage_B[j] - matrix[i,j] for i in range(9)] for j in range(9)]
        difference_matrix = np.array(difference_matrix).T

#显示最终结果
finish = 1

perfect_matches = find_perfect_matching(difference_matrix)
for i in range(9):
    for j in range(9):
        if (i,j) not in perfect_matches:
            matrix[i,j] = 0
draw_picture()