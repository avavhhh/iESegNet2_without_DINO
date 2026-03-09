import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.autograd import Variable
import os
from .lib.EGANet import EGANetModel
from .utils.dataloader import PolypDataset, get_loader, test_dataset
from .utils.loss import DeepSupervisionLoss
from .utils.utils import AvgMeter, clip_gradient
from datetime import datetime
from torch.optim.lr_scheduler import MultiStepLR, LambdaLR
from torch.utils.tensorboard import SummaryWriter

from tqdm import tqdm
import time
import swanlab

# 引入解耦后的配置文件
from config import Config as cfg


# 指标计算
def calculate_metrics(pred_logits, gt_mask, threshold=0.5):
    """
    计算 IoU, Pixel Accuracy (PA), Boundary F1 (BF1)
    利用 GPU 张量计算以保证训练速度
    """
    # 1. 预测图转为概率 (Sigmoid) 并进行二值化
    pred_prob = torch.sigmoid(pred_logits)
    pred_bin = (pred_prob > threshold).float()
    gt_bin = (gt_mask > 0.5).float()

    # --- 计算 IoU ---
    intersection = (pred_bin * gt_bin).sum(dim=(2, 3))
    union = pred_bin.sum(dim=(2, 3)) + gt_bin.sum(dim=(2, 3)) - intersection
    iou = (intersection + 1e-6) / (union + 1e-6)

    # --- 计算 Pixel Accuracy (PA) ---
    correct = (pred_bin == gt_bin).float()
    pa = correct.sum(dim=(2, 3)) / (gt_bin.shape[2] * gt_bin.shape[3])

    # --- 计算 Boundary F1 (BF1) ---
    # 利用 MaxPool 实现形态学边界提取: 边界 = 膨胀图 - 腐蚀图
    pred_dilate = F.max_pool2d(pred_bin, kernel_size=3, stride=1, padding=1)
    pred_erode = -F.max_pool2d(-pred_bin, kernel_size=3, stride=1, padding=1)
    pred_bound = pred_dilate - pred_erode

    gt_dilate = F.max_pool2d(gt_bin, kernel_size=3, stride=1, padding=1)
    gt_erode = -F.max_pool2d(-gt_bin, kernel_size=3, stride=1, padding=1)
    gt_bound = gt_dilate - gt_erode

    # 计算边界的 Precision 和 Recall
    bound_intersection = (pred_bound * gt_bound).sum(dim=(2, 3))
    pred_bound_sum = pred_bound.sum(dim=(2, 3))
    gt_bound_sum = gt_bound.sum(dim=(2, 3))

    precision_b = (bound_intersection + 1e-6) / (pred_bound_sum + 1e-6)
    recall_b = (bound_intersection + 1e-6) / (gt_bound_sum + 1e-6)

    bf1 = 2 * precision_b * recall_b / (precision_b + recall_b + 1e-6)

    return iou.mean(), pa.mean(), bf1.mean()


class EarlyStopping:
    """
    无验证集场景下的早停策略
    基于训练损失趋势和收敛性判断
    """

    def __init__(self, patience=15, min_delta=1e-4, window_size=5,
                 min_improvement_rate=0.005, save_path=None):
        """
        Args:
            patience: 容忍多少个 epoch 未改善
            min_delta: 认为有改善的最小损失变化量
            window_size: 滑动窗口大小，用于计算平滑损失
            min_improvement_rate: 最小改善率 (相对变化)
            save_path: 最佳模型保存路径
        """
        self.patience = patience
        self.min_delta = min_delta
        self.window_size = window_size
        self.min_improvement_rate = min_improvement_rate
        self.save_path = save_path

        self.counter = 0  # 未改善计数器
        self.best_loss = None
        self.best_epoch = 0
        self.loss_history = []  # 损失历史记录
        self.early_stop = False
        self.best_model_state = None

    def step(self, current_loss, epoch, model):
        """
        每个 epoch 结束后调用，判断是否应该早停
        Returns:
            bool: 是否触发早停
        """
        self.loss_history.append(current_loss)

        # 初始化最佳损失
        if self.best_loss is None:
            self.best_loss = current_loss
            self.best_epoch = epoch
            self.best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            return False

        # 计算滑动窗口平均损失
        if len(self.loss_history) >= self.window_size:
            recent_losses = self.loss_history[-self.window_size:]
            window_avg_loss = sum(recent_losses) / self.window_size

            # 计算改善率
            improvement = (self.best_loss - window_avg_loss) / self.best_loss
            relative_improvement = abs(window_avg_loss - self.best_loss) / (self.best_loss + 1e-8)

            # 判断是否有显著改善
            has_improved = (window_avg_loss < self.best_loss - self.min_delta) and \
                           (improvement > self.min_improvement_rate)

            if has_improved:
                self.best_loss = window_avg_loss
                self.best_epoch = epoch
                self.best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                self.counter = 0
            else:
                self.counter += 1

                # 检查是否触发早停
                if self.counter >= self.patience:
                    self.early_stop = True
                    tqdm.write(f"\n[Early Stopping] Triggered at epoch {epoch}!")
                    tqdm.write(f"Best epoch: {self.best_epoch} | Best loss: {self.best_loss:.6f}")

                    # 保存最佳模型
                    if self.save_path:
                        best_model_file = os.path.join(self.save_path, 'iESegNet2_without_DINO_best.pth')
                        torch.save(self.best_model_state, best_model_file)
                        tqdm.write(f"[Best Model Saved:] {best_model_file}")

                    return True
        else:
            # 初期阶段，只更新最佳损失
            if current_loss < self.best_loss - self.min_delta:
                self.best_loss = current_loss
                self.best_epoch = epoch
                self.best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                self.counter = 0
            else:
                self.counter += 1

        return False

    def get_status(self):
        """获取早停状态信息"""
        return {
            'best_epoch': self.best_epoch,
            'best_loss': self.best_loss,
            'counter': self.counter,
            'remaining_patience': self.patience - self.counter
        }


# 功能2修改：在此处增加 scheduler 参数，为了能在保存断点时保存学习率状态
def train(train_loader, model, optimizer, scheduler, epoch, criteria_loss, writer, device, total_step, early_stopper=None):
    model.train()

    # ---- multi-scale training ----
    size_rates = cfg.size_rates
    # 实例化指标记录器
    loss_record = AvgMeter()
    iou_record = AvgMeter()
    pa_record = AvgMeter()
    bf1_record = AvgMeter()

    # 功能1：加入进度条 (tqdm)，显示当前进度和预估时间
    pbar = tqdm(train_loader, total=total_step, desc=f"Epoch [{epoch:03d}/{cfg.epoch:03d}]")
    start_time = time.time()  # 记录 Epoch 开始时间

    for i, pack in enumerate(pbar, start=1):
        for rate in size_rates:
            optimizer.zero_grad()
            # ---- data prepare ----
            images, gts = pack
            images = Variable(images).to(device)
            gts = Variable(gts).to(device)

            # 使用配置文件的 trainsize
            trainsize = int(round(cfg.trainsize * rate / 32) * 32)
            if rate != 1:
                images = F.interpolate(images, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
                gts = F.interpolate(gts, size=(trainsize, trainsize), mode='bilinear', align_corners=True)

            predicts = model(images)
            loss = criteria_loss(predicts, gts)

            writer.add_scalar("Loss/train", loss.item(), epoch * total_step + i)

            loss.backward()
            clip_gradient(optimizer, cfg.grad_norm)
            optimizer.step()

            if rate == 1:
                loss_record.update(loss.item(), cfg.batchsize)

                # ==== 提取主输出特征图计算各项评估指标 ====
                main_pred = predicts[0].detach()  # detach() 取消梯度追踪，避免内存泄漏
                iou, pa, bf1 = calculate_metrics(main_pred, gts)

                iou_record.update(iou.item(), cfg.batchsize)
                pa_record.update(pa.item(), cfg.batchsize)
                bf1_record.update(bf1.item(), cfg.batchsize)

        # 获取当前的学习率
        current_lr = optimizer.param_groups[0]['lr']

        # 功能1：在进度条右侧动态显示当前损失、学习率等详细指标参数
        pbar.set_postfix({
            'Loss': f'{loss_record.show():.4f}',
            'IoU': f'{iou_record.show():.4f}',
            'PA': f'{pa_record.show():.4f}',
            'LR': f'{current_lr:.6f}'
        })

        # --- SwanLab 记录：Step 级别信息 ---
        if i % cfg.print_freq == 0 or i == total_step:
            swanlab.log({
                "Train/Loss": loss_record.show(),
                "Train_Step/IoU": iou_record.show(),
                "Train_Step/Pixel_Accuracy": pa_record.show(),
                "Train_Step/Boundary_F1": bf1_record.show(),
                "Train/Learning_Rate": current_lr,
                "Train_Step/Epoch": epoch,
            }, step=epoch * total_step + i)

    # 功能1：计算当前 Epoch 所花费的时间，并用 tqdm.write 替代 print 避免破坏进度条排版
    epoch_time = time.time() - start_time
    # --- SwanLab 记录：Epoch 级别汇总信息 ---
    swanlab.log({
        "Train_Epoch/Loss": loss_record.show(),
        "Train_Epoch/IoU": iou_record.show(),
        "Train_Epoch/Pixel_Accuracy": pa_record.show(),
        "Train_Epoch/Boundary_F1": bf1_record.show(),
        "Train_Epoch/Time_s": epoch_time,
    }, step=epoch)
    tqdm.write(f"[*] {datetime.now()} Epoch [{epoch:03d}/{cfg.epoch:03d}] Finished. Time: {epoch_time:.2f}s "
               f"| Loss: {loss_record.show():.4f} | IoU: {iou_record.show():.4f} "
               f"| PA: {pa_record.show():.4f} | BF1: {bf1_record.show():.4f}")

    # 早停判断
    should_stop = False
    if early_stopper is not None:
        should_stop = early_stopper.step(loss_record.show(), epoch, model)

        # 记录早停相关指标到 SwanLab
        status = early_stopper.get_status()
        swanlab.log({
            "EarlyStopping/Best_Loss": status['best_loss'],
            "EarlyStopping/Best_Epoch": status['best_epoch'],
            "EarlyStopping/Patience_Counter": status['counter'],
            "EarlyStopping/Remaining_Patience": status['remaining_patience']
        }, step=epoch)

    # 获取保存路径
    save_path = cfg.save_path
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # 功能2：断点保存功能。每个 Epoch 结束后更新 latest_checkpoint
    # 保存所有的网络状态，确保无论因为什么原因暂停，都可以无缝衔接
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'loss': loss_record.show(),
        'best_loss': early_stopper.best_loss if early_stopper else loss_record.show(),
        'best_epoch': early_stopper.best_epoch if early_stopper else epoch
    }
    latest_save_file = os.path.join(save_path, 'iESegNet2_without_DINO_latest.pth')
    torch.save(checkpoint, latest_save_file)

    # 正常按频率保存纯模型权重（用于后续测试和推理）
    if (epoch + 1) % cfg.save_freq == 0:
        save_file = os.path.join(save_path, 'iESegNet2_without_DINO-%d.pth' % epoch)
        torch.save(model.state_dict(), save_file)
        tqdm.write(f'[Saving Snapshot:] {save_file}')

    return should_stop


if __name__ == '__main__':
    # 功能3：SwanLab 初始化，将 config 中的重要超参数同步到后台
    swanlab.init(
        project="iESegNet2_without_DINO",
        experiment_name="iESegNet2_without_DINO_Training",
        config={
            "epoch": cfg.epoch,
            "lr": cfg.lr,
            "batchsize": cfg.batchsize,
            "trainsize": cfg.trainsize,
            "size_rates": cfg.size_rates,
            "grad_norm": cfg.grad_norm,
            "weight_decay": cfg.weight_decay,
            "momentum": cfg.momentum,
            "early_stopping_patience": 15,
            "early_stopping_min_delta": 1e-3,
            "early_stopping_window": 5
        }
    )

    writer = SummaryWriter(log_dir=cfg.log_dir)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    model = EGANetModel()

    if cfg.mgpu and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    model.to(device)

    params = filter(lambda p: p.requires_grad, model.parameters())

    optimizer = torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)

    lr_lambda = lambda epoch: 1.0 - pow((epoch / cfg.epoch), cfg.power)
    scheduler = LambdaLR(optimizer, lr_lambda)

    criteria_loss = DeepSupervisionLoss(typeloss="StructureLoss")

    image_root = '{}/image/'.format(cfg.train_path)
    gt_root = '{}/mask/'.format(cfg.train_path)

    train_loader = get_loader(image_root, gt_root, batchsize=cfg.batchsize, trainsize=cfg.trainsize)
    total_step = len(train_loader)

    if torch.cuda.is_available():
        print("Device:", torch.cuda.get_device_name(0))
    print("#" * 20, "Start Training", "#" * 20)

    pytorch_total_params = sum(p.numel() for p in filter(lambda p: p.requires_grad, model.parameters()))
    print(f"Trainable Parameters: {pytorch_total_params}")

    # 断点续接
    start_epoch = 0
    latest_save_file = os.path.join(cfg.save_path, 'iESegNet2_without_DINO_latest.pth')

    # 初始化早停策略
    early_stopper = None
    if cfg.use_early_stopping:
        early_stopper = EarlyStopping(
            patience=cfg.es_patience,
            min_delta=cfg.es_min_delta,
            window_size=cfg.es_window_size,
            min_improvement_rate=cfg.es_min_improvement_rate,
            save_path=cfg.save_path
        )

    if os.path.exists(latest_save_file):
        print(f"[*] Found checkpoint at {latest_save_file}, loading to resume training...")
        checkpoint = torch.load(latest_save_file, map_location=device)
        start_epoch = checkpoint['epoch'] + 1
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        if 'best_loss' in checkpoint and 'best_epoch' in checkpoint:
            early_stopper.best_loss = checkpoint['best_loss']
            early_stopper.best_epoch = checkpoint['best_epoch']
            print(
                f"[*] Restored early stopping state: best_loss={checkpoint['best_loss']:.6f}, best_epoch={checkpoint['best_epoch']}")

        print(f"[*] Successfully resumed from epoch {checkpoint['epoch']}. Next up: epoch {start_epoch}")
    # =======================================================

    print("#" * 20, "Training Configuration", "#" * 20)
    if cfg.use_early_stopping:
        print(f"Early Stopping: ENABLED (patience={cfg.es_patience}, window={cfg.es_window_size})")
    else:
        print("Early Stopping: DISABLED")
    print("#" * 20)

    for epoch in range(start_epoch, cfg.epoch):
        # 增加传入 scheduler 以供在内部保存调度器状态
        should_stop = train(train_loader, model, optimizer, scheduler, epoch, criteria_loss, writer, device, total_step, early_stopper)
        scheduler.step()

        # 检查是否需要提前终止训练循环
        if should_stop:
            print(f"\n[Early Stopping] Training terminated at epoch {epoch + 1}")
            print(f"Best model was saved at epoch {early_stopper.best_epoch}")
            break

    writer.close()
    swanlab.finish()
