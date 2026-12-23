def _dequeue_and_enqueue(self, keys, labels,
                         segment_queue, segment_queue_ptr,
                         pixel_queue, pixel_queue_ptr):
    batch_size = keys.shape[0]  # 获取批次大小，即处理的点云数量
    feat_dim = keys.shape[1]  # 获取特征维度

    # 将标签重塑为 [batch_size, -1, -1] 形状，以匹配特征维度
    labels = labels[:, ::self.network_stride, ::self.network_stride]

    # 遍历每个批次
    for bs in range(batch_size):
        # 提取当前批次的特征和标签
        this_feat = keys[bs].contiguous().view(feat_dim, -1)
        this_label = labels[bs].contiguous().view(-1)

        # 获取当前标签中唯一标签的索引
        this_label_ids = torch.unique(this_label)

        # 遍历唯一标签索引
        for lb in this_label_ids:
            idxs = (this_label == lb).nonzero()  # 获取当前标签的索引

            # 分割特征入队列并出列
            feat = torch.mean(this_feat[:, idxs], dim=1).squeeze(1)  # 计算均值并压缩
            ptr = int(segment_queue_ptr[lb])  # 获取分割特征在队列中的位置指针
            segment_queue[lb, ptr, :] = nn.functional.normalize(feat.view(-1), p=2, dim=0)  # 归一化特征并存入队列
            segment_queue_ptr[lb] = (segment_queue_ptr[lb] + 1) % self.memory_size  # 更新指针位置

            # 像素特征入队列并出列
            num_pixel = idxs.shape[0]  # 获取索引数量
            perm = torch.randperm(num_pixel)  # 随机排列索引
            K = min(num_pixel, self.pixel_update_freq)  # 计算更新像素特征的数量
            feat = this_feat[:, perm[:K]]  # 提取像素特征
            feat = torch.transpose(feat, 0, 1)  # 转置特征张量以匹配队列形状
            ptr = int(pixel_queue_ptr[lb])  # 获取像素特征在队列中的位置指针

            # 如果指针加更新数量超出队列大小，则从队列开头开始存储
            if ptr + K >= self.memory_size:
                pixel_queue[lb, -K:, :] = nn.functional.normalize(feat, p=2, dim=1)  # 归一化特征并存入队列
                pixel_queue_ptr[lb] = 0  # 重置指针位置
            else:
                pixel_queue[lb, ptr:ptr + K, :] = nn.functional.normalize(feat, p=2, dim=1)  # 归一化特征并存入队列
                pixel_queue_ptr[lb] = (pixel_queue_ptr[lb] + 1) % self.memory_size  # 更新指针位置