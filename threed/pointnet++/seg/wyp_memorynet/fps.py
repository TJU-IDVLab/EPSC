import os
import glob
import numpy as np

if __name__ == "__main__":

    # path = "/mnt/Disk16T/pjb/point_cloud_seg/threed_data/data/processed_s3dis"
    # room_list = os.listdir(path)
    # room_list = list(filter(lambda x : f'Area_5' in x, room_list))

    root_dir = '/mnt/Disk16T/pjb/point_cloud_seg/threed_data/data/Stanford3dDataset_v1.2_Aligned_Version/Area_5'

    file_num = 0
    point_num = 0

    # 遍历根目录下的每个子目录
    from tqdm import tqdm 
    for subdir in tqdm(os.listdir(root_dir), desc="Processing subdirectories"):
        subdir_path = os.path.join(root_dir, subdir)
        if os.path.isdir(subdir_path):
            # print(f"Processing directory: {subdir_path}")
            
            # 遍历子目录中的所有 .txt 文件
            txt_files = glob.glob(os.path.join(subdir_path, 'Annotations', '*.txt'))
            num_txt_files = len(txt_files)
            # print(f"Number of .txt files in {subdir_path}: {num_txt_files}")
            file_num = file_num + num_txt_files
            
            # 统计每个 .txt 文件的行数
            for txt_file in txt_files:
                with open(txt_file, 'r') as f:
                    lines = f.readlines()
                    num_lines = len(lines)
                    # print(f"File: {txt_file}, Number of lines: {num_lines}")
                    point_num = point_num + num_lines

    print(f"total files = {file_num}, total points = {point_num}")
    # total files = 2346, total points = 78589349

    """
    78589349/2346*0.1067/24000
    """