import torch
import numpy as np
from torch.utils.data import DataLoader
import sys
from tqdm import tqdm
from pathlib import Path

sys.path.append('/mnt/Disk16T/pjb/point_cloud_seg/threed/data_engine')
from dataset import S3dis
from data_aug_tensor import *
from data_aug import *

sys.path.append('/mnt/Disk16T/pjb/point_cloud_seg/threed/pointnet++/seg')
from memorynet_seg_x3x2 import Memorynet
from pointnet2_seg_amp import Pointnet2


#############################################
# 颜色映射
#############################################
def gen_color(y):
    color_map = [[0, 255, 0], [0, 0, 255], [136, 206, 250],
                 [255, 255, 0], [255, 0, 255], [219, 90, 107],
                 [107, 142, 35], [255, 165, 0], [153, 50, 204],
                 [139, 26, 26], [0, 100, 0], [156, 156, 156], [0, 0, 0]]
    color_map = np.asarray(color_map, dtype=np.float32)
    res = np.zeros((len(y), 3))
    for i in range(13):
        mask = (y == i)
        res[mask] = color_map[i]
    return res

def test_single_model(dataloader, test_transform, model, device, model_path, save_path, is_base):
    model.load_state_dict(torch.load(model_path, map_location=device)['model_state_dict'])
    model.eval()

    save_path.mkdir(parents=True, exist_ok=True)

    pbar = tqdm(dataloader)
    with torch.no_grad():
        for pos, color, y, sort_idx, counts, name in pbar:

            pos = pos.to(device)
            color = color.to(device)
            y = y.to(device)

            sort_idx = sort_idx.squeeze().numpy()
            counts = counts.squeeze().numpy()

            all_pred = torch.zeros((1, 13, pos.shape[1]), device=device)
            all_idx = torch.zeros((1, pos.shape[1]), device=device)

            for i in range(counts.max()):
                idx_select = np.cumsum(np.insert(counts, 0, 0)[0:-1]) + i % counts
                idx_select = sort_idx[idx_select]
                np.random.shuffle(idx_select)
                all_idx[0, idx_select] += 1

                cur_pos = pos[:, idx_select, :]
                cur_color = color[:, idx_select, :]
                cur_pos = cur_pos - cur_pos.min(dim=1, keepdim=True)[0]

                cur_pos, cur_color, _ = test_transform(cur_pos, cur_color, None)
                if is_base:
                    cur_pred = model(cur_pos, cur_color)            # cur_pred shape: (1, 13, M)
                else:
                    cur_pred, _ = model(cur_pos, cur_color)       # cur_pred shape: (1, 13, M)

                all_pred[:, :, idx_select] += cur_pred

            # 取平均预测 (1, 13, N)
            all_pred = all_pred / all_idx.unsqueeze(1)

            # ==========================
            # ⭐⭐ 直接保存模型 raw logits ⭐⭐
            # ==========================

            scene_name = name[0].split('/')[-1][:-4]
            save_file = save_path / f"{scene_name}.txt"

            logits = all_pred.squeeze(0).transpose(0, 1).cpu().numpy()
            # logits shape: (N, 13)

            pos_np = pos[0].cpu().numpy()   # (N, 3)

            save_arr = np.concatenate([pos_np, logits], axis=1)
            # shape = (N, 3 + 13)

            header = "x y z " + " ".join([f"logit_{i}" for i in range(13)])
            np.savetxt(save_file, save_arr, fmt="%.6f", header=header)
            break
    return logits    


if __name__ == "__main__":

    device = 'cuda:0'

    ###############################
    # 加载两个模型
    ###############################
    baseline_model = Pointnet2(13).to(device)
    memory_model = Memorynet(13).to(device)

    baseline_ckpt = "/mnt/Disk16T/pjb/point_cloud_seg/threed/pointnet++/seg/checkpoints/pointnet2_seg_amp.pth"
    memory_ckpt = "/mnt/Disk16T/pjb/point_cloud_seg/threed/pointnet++/seg/checkpoints/memorynet_seg_x3x2.pth"

    ###############################
    # 数据
    ###############################
    test_aug = Compose([PointCloudFloorCenteringTensor(), ColorNormalizeTensor()])
    test_dataset = S3dis('/mnt/Disk16T/pjb/point_cloud_seg/threed_data/data/processed_s3dis',
                         split='test', loop=1, test_area=5)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=8)

    ###############################
    # 保存目录
    ###############################
    save_root = Path("/mnt/Disk16T/pjb/point_cloud_seg/threed/pointnet++/seg/pjb_cmp_logit_results")
    baseline_save = save_root / "baseline"
    memory_save = save_root / "memorynet"
    baseline_save.mkdir(parents=True, exist_ok=True)
    memory_save.mkdir(parents=True, exist_ok=True)
    print("mkdir ok")

    ###############################
    # 分别测试两个模型
    ###############################
    print(">>> Testing Baseline model...")
    logits_base = test_single_model(test_loader, test_aug, baseline_model, device, baseline_ckpt, baseline_save, is_base=True)

    print(">>> Testing MemoryNet model...")
    logits_mem = test_single_model(test_loader, test_aug, memory_model, device, memory_ckpt, memory_save, is_base=False)


    # 1. 计算每个点的最大值
    max_base = logits_base.max(axis=1)  # shape (N,)
    max_mem  = logits_mem.max(axis=1)   # shape (N,)

    # 2. 找到 logits_mem 的最大值大于 logits_base 的点，并且最大值为第七个类别
    mask = (max_mem > max_base) & (logits_mem[:, 6] == max_mem)  # shape (N,)

    

    # 3. 筛选符合条件的索引
    indices = np.where(mask)[0]

    # 4. 如果符合条件的点超过100，取前100个
    if len(indices) > 100:
        indices = indices[:100]

    # 5. 提取对应 logits
    selected_logits_mem  = logits_mem[indices, :]   # shape (<=100, 13)
    selected_logits_base = logits_base[indices, :]  # shape (<=100, 13)

    # 6. 保存到文件
    save_file_mem  = save_root / "selected_logits_memorynet.txt"
    save_file_base = save_root / "selected_logits_baseline.txt"
    header = "logit_0 logit_1 logit_2 logit_3 logit_4 logit_5 logit_6 logit_7 logit_8 logit_9 logit_10 logit_11 logit_12"
    np.savetxt(save_file_mem, selected_logits_mem, fmt="%.2f", header=header)
    np.savetxt(save_file_base, selected_logits_base, fmt="%.2f", header=header)



    print(">>> Done! 结果已输出到：", save_root)
