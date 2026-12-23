import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import random
import os

def modify_point_cloud_color(input_file, atten_file , output_file, cmap_name='magma'):
    """
    修改点云文件的颜色值为指定颜色映射范围内的随机颜色
    
    参数:
    input_file: 输入点云文件路径
    output_file: 输出点云文件路径
    cmap_name: 颜色映射名称，默认为'magma'
    """
    # 读取点云数据
    points = []
    quanzhong = []
    with open(input_file, 'r') as f:
        for line in f:
            values = line.strip().split(' ')
            # 前几列是点的坐标，后三列是原始RGB颜色（此处忽略原始值）
            point = values[:]
            points.append(point)
            # color = values[3:]
            # colors.append(color)
    with open(atten_file, "r") as f:
        for line in f:
            val = line.strip()
            quanzhong.append(val)
    # 获取指定的颜色映射
    cmap = plt.get_cmap(cmap_name)
    
    # 生成随机颜色并保存修改后的点云
    with open(output_file, 'w') as f:
        for index,point in enumerate(points):
            # 生成0-1之间的随机值，对应颜色映射中的颜色
            # if colors[index] == ['0.000000', '255.000000', '0.000000']:
            #     random_val = random.uniform(0.4,0.95)
            # else:
            #     random_val = random.uniform(0.05,0.7)
            # random_val = random.uniform()
            # 从颜色映射中获取RGBA值，并转换为RGB整数（0-255）
            rgba = cmap(float(quanzhong[index]))
            r, g, b = [int(c * 255) for c in rgba[:3]]
            
            # 组合成新的点数据行（坐标+新RGB）
            new_line = ','.join(point) + f',{r},{g},{b}\n'
            f.write(new_line)
    
    print(f"点云颜色修改完成，已保存至: {output_file}")

def visualize_color_range(cmap_name='magma', output_image=None):
    """
    可视化指定颜色映射的颜色范围
    
    参数:
    cmap_name: 颜色映射名称，默认为'magma'
    output_image: 输出图像路径，若为None则显示图像
    """
    # 获取指定的颜色映射
    cmap = plt.get_cmap(cmap_name)
    
    # 创建颜色棒图像
    fig, ax = plt.subplots(figsize=(10, 2))
    fig.subplots_adjust(bottom=0.5)
    cbar = plt.colorbar(plt.cm.ScalarMappable(cmap=cmap), cax=ax, orientation='horizontal')
    cbar.set_label('颜色范围', fontsize=12)
    
    # 在颜色棒两端标注
    ax.text(0, -0.3, f'start', ha='left', fontsize=10)
    ax.text(1, -0.3, f'end', ha='right', fontsize=10)
    
    if output_image:
        plt.savefig(output_image, dpi=300, bbox_inches='tight')
        print(f"颜色范围可视化已保存至: {output_image}")
    else:
        plt.show()
    
    plt.close(fig)

def main():
    # 输入输出文件路径（请根据实际情况修改）
    input_file = '/mnt/Disk16T/pjb/point_cloud_seg/threed/pointnet++/partseg/pos.txt'
    atten_file = "/mnt/Disk16T/pjb/point_cloud_seg/threed/pointnet++/partseg/attn_map_rf_17.txt"
    output_file = '/mnt/Disk16T/pjb/point_cloud_seg/threed/pointnet++/partseg/new_attn_map_17.txt'
    color_bar_image = 'color_range_visualization.png'
    
    # 使用magma颜色映射
    cmap_name = 'gist_stern'
    
    # 修改点云颜色
    modify_point_cloud_color(input_file, atten_file, output_file, cmap_name)
    
    # 可视化颜色范围
    # visualize_color_range(cmap_name, color_bar_image)

if __name__ == "__main__":
    main()    