# config.py

class Config:
    # ==========================
    # 训练基础参数
    # ==========================
    epoch = 200
    lr = 1e-4
    grad_norm = 0.5
    batchsize = 16
    weight_decay = 1e-5
    momentum = 0.9  # 原本的 mt 参数
    power = 0.5

    # ==========================
    # 数据与路径参数
    # ==========================
    trainsize = 512
    train_path = '../../iESegNet_model/iESegNet/data/TrainDataset'
    train_save_name = 'iESegNet2_without_DINO_result'

    # 自动生成的保存路径
    save_path = f'checkpoints/{train_save_name}/'
    log_dir = f'logs/{train_save_name}/'

    # ==========================
    # 多尺度训练参数
    # ==========================
    # 图像缩放比例，原代码中写死在 train 函数内部
    size_rates = [0.75, 1, 1.25]

    # ==========================
    # 硬件与环境参数
    # ==========================
    # 是否开启多GPU (使用布尔值替代原本的字符串)
    mgpu = False

    # ==========================
    # 记录与保存频率
    # ==========================
    print_freq = 30  # 每多少个step打印一次日志
    save_freq = 30  # 每多少个epoch保存一次权重

    # ==========================
    # 早停策略参数
    # ==========================
    use_early_stopping = True  # 是否启用早停

    # 早停核心参数
    es_patience = 15  # 允许多少个 epoch 未改善 (建议设为 epoch 的 5%-10%)
    es_min_delta = 1e-3  # 认为有改善的最小损失变化量
    es_window_size = 5  # 滑动窗口大小 (用于平滑损失波动)
    es_min_improvement_rate = 0.0025  # 最小改善率 (相对变化，0.5%)
