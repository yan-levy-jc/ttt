'''
这个版本引起了早停、调整学习率、以及验证集，忽略初相的误差，并引入残差学习
'''


import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import pandas as pd
import joblib
import os
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

# --------------------------
# 1. 核心配置（可根据需求调整）
# --------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# 数据配置
INPUT_LENGTH = 44000 # 序列长度（需与CSV一致）
INPUT_DATA_PATH = "g_psf.csv"
OUTPUT_DATA_PATH = "g_ideal.csv"
MODEL_SAVE_DIR = "saved_models"
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

# 训练配置
BATCH_SIZE = 2
EPOCHS = 100  # 延长训练轮数（配合早停）
LEARNING_RATE = 3e-4  # 调整初始学习率
VAL_SPLIT = 0.2  # 20%验证集
PATIENCE = 15  # 早停耐心值
MIN_DELTA = 1e-6  # 最小损失下降阈值
WEIGHT_DECAY = 1e-5  # L2正则系数

# --------------------------
# 2. 数据集类（含数据增强）
# --------------------------
class SequenceDataset(Dataset):
    def __init__(self, data_x, data_y, augment=False):
        self.x = torch.tensor(data_x, dtype=torch.float32).unsqueeze(1)  # (N,1,86400)
        self.y = torch.tensor(data_y, dtype=torch.float32).unsqueeze(1)
        self.augment = augment  # 训练时开启数据增强

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        x = self.x[idx]
        y = self.y[idx]
        
        # 数据增强：添加微小周期噪声（仅训练集）
        if self.augment:
            noise = torch.randn_like(x) * 0.01  # 噪声强度0.01（可调整）
            x = x + noise
            x = torch.clamp(x, 0, 1)  # 确保归一化范围不变
        
        return x, y

# --------------------------
# 3. 数据读取函数（稳定可靠）
# --------------------------
def load_real_data(input_path, output_path):
    # 检查文件存在性
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"输入文件不存在：{input_path}")
    if not os.path.exists(output_path):
        raise FileNotFoundError(f"输出文件不存在：{output_path}")

    # 读取CSV（兼容带BOM格式）
    try:
        df_x = pd.read_csv(
            input_path,
            index_col=False,
            skip_blank_lines=True,
            header=None,
            dtype=np.float32,
            encoding="utf-8-sig"
        )
        df_y = pd.read_csv(
            output_path,
            index_col=False,
            skip_blank_lines=True,
            header=None,
            dtype=np.float32,
            encoding="utf-8-sig"
        )
    except Exception as e:
        raise RuntimeError(f"CSV读取失败：{str(e)}")

    # 转置（样本数→行，序列长度→列）
    data_x = df_x.values.transpose()
    data_y = df_y.values.transpose()
    print(f"读取后原始形状：输入{data_x.shape}，输出{data_y.shape}")

    # 确保序列长度为INPUT_LENGTH
    def ensure_full_length(data, name):
        current_len = data.shape[1]
        if current_len == INPUT_LENGTH:
            print(f"✅ {name}数据长度正确（{current_len}）")
            return data
        elif current_len < INPUT_LENGTH:
            pad_len = INPUT_LENGTH - current_len
            padding = np.zeros((data.shape[0], pad_len), dtype=np.float32)
            data = np.hstack((data, padding))
            print(f"✅ {name}数据补全（{current_len}→{INPUT_LENGTH}）")
            return data
        else:
            data = data[:, :INPUT_LENGTH]
            print(f"✅ {name}数据截断（{current_len}→{INPUT_LENGTH}）")
            return data

    data_x = ensure_full_length(data_x, "输入")
    data_y = ensure_full_length(data_y, "输出")

    # 数据有效性验证
    assert data_x.shape[1] == INPUT_LENGTH and data_y.shape[1] == INPUT_LENGTH, "长度不匹配！"
    assert data_x.shape[0] == data_y.shape[0], "样本数不一致！"
    assert not np.isnan(data_x).any() and not np.isinf(data_x).any(), "输入数据异常！"
    assert not np.isnan(data_y).any() and not np.isinf(data_y).any(), "输出数据异常！"

    # 归一化（0~2π → 0~1）
    max_val = 2 * np.pi
    data_x = data_x / max_val
    data_y = data_y / max_val

    # 保存缩放因子
    scale_path = os.path.join(MODEL_SAVE_DIR, "scale_factor.pkl")
    joblib.dump(max_val, scale_path)
    print(f"✅ 缩放因子保存到：{scale_path}")

    # 验证归一化效果
    print(f"数据归一化完成！输入范围：[{data_x.min():.3f}, {data_x.max():.3f}]")
    print(f"输出范围：[{data_y.min():.3f}, {data_y.max():.3f}]")
    print(f"样本数：{data_x.shape[0]}，序列长度：{data_x.shape[1]}")
    
    return data_x, data_y

# --------------------------
# 4. 周期损失函数（核心改进）
# --------------------------
# --------------------------
# 4. 周期损失函数（FFT高效版，忽略初相误差）
# --------------------------
import torch.fft

class PhaseInvariantLoss(nn.Module):
    """
    使用FFT计算循环互相关的相位不变损失：
    自动估计最佳平移量并计算周期性MSE。
    """
    def __init__(self, period=2*np.pi):
        super().__init__()
        self.period = period

    @torch.no_grad()
    def find_best_shift(self, pred, target):
        """
        通过FFT互相关找到最佳循环平移。
        pred, target: [B, 1, L]
        返回 shifts: [B] (每个样本的最佳偏移)
        """
        B, _, L = pred.shape
        # 互相关 via FFT
        pred_f = torch.fft.rfft(pred, dim=2)#实值快速傅里叶变换
        target_f = torch.fft.rfft(target, dim=2)
        corr = torch.fft.irfft(pred_f * torch.conj(target_f), n=L, dim=2)
        shifts = torch.argmax(corr, dim=2).squeeze(1)
        return shifts

    def forward(self, pred, target):
        B, _, L = pred.shape
        pred = pred * self.period
        target = target * self.period

        # 找最佳平移量
        shifts = self.find_best_shift(pred, target)

        total_loss = 0.0
        # for i in range(B):
        #     shifted = torch.roll(pred[i:i+1], shifts=int(shifts[i]), dims=2)
        #     diff = torch.abs(shifted - target[i:i+1])
        #     periodic_diff = torch.min(diff, self.period - diff)#可以保证 1.9pi和0.1pi的误差对于0是一样的
        #     total_loss += torch.mean(periodic_diff ** 2)

        # return total_loss / B

        # 创建一个索引矩阵，用于批量循环平移
        batch_idx = torch.arange(B, device=pred.device)[:, None]  # [B,1]
        seq_idx = torch.arange(L, device=pred.device)[None, :]   # [1,L]

        # 对每个样本的索引进行平移
        shifted_idx = (seq_idx - shifts[:, None]) % L  # [B,L]
        # 使用 gather 批量索引
        shifted = pred[batch_idx, 0, shifted_idx]  # [B,L]
        shifted = shifted.unsqueeze(1)             # [B,1,L]，保持原始通道维度

        # 计算周期误差
        diff = torch.abs(shifted - target)                    # [B,1,L]
        periodic_diff = torch.min(diff, self.period - diff)   # [B,1,L]

        # 平均得到 batch loss
        total_loss = torch.mean(periodic_diff ** 2)
        return total_loss / B

# --------------------------
# 5. 模型定义（增强容量）
# --------------------------
class PeriodicEmbedding(nn.Module):
    def __init__(self, embed_dim=64, period=2*np.pi):
        super().__init__()
        self.period = period
        self.embed_dim = embed_dim
        self.freqs = nn.Parameter(torch.randn(embed_dim // 2) * 1.0)

    def forward(self, x):
        x = x * self.period
        freqs = self.freqs.unsqueeze(0).unsqueeze(2)
        x_embed = x * freqs
        x_embed = torch.cat([torch.sin(x_embed), torch.cos(x_embed)], dim=1)
        return x_embed

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _ = x.shape
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y

class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding=0, bias=False):
        super().__init__()
        self.depthwise = nn.Conv1d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=in_channels,
            bias=bias
        )
        self.pointwise = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            bias=bias
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

# class Conv1DModel(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.periodic_embed = PeriodicEmbedding(embed_dim=64)
#         self.attention = ChannelAttention(512)

#         # 编码器（增强容量：通道数从64→128起步）
#         self.encoder = nn.Sequential(
#             DepthwiseSeparableConv1d(in_channels=65, out_channels=128, kernel_size=601, padding=300),
#             nn.Dropout1d(0.2),  # 提高Dropout抑制过拟合
#             nn.Conv1d(128, 128, kernel_size=3, stride=2, padding=1, bias=False),
#             nn.BatchNorm1d(128),
#             nn.ReLU(inplace=True),
            
#             DepthwiseSeparableConv1d(in_channels=128, out_channels=256, kernel_size=11, padding=5),
#             nn.Dropout1d(0.2),
#             nn.Conv1d(256, 256, kernel_size=3, stride=2, padding=1, bias=False),
#             nn.BatchNorm1d(256),
#             nn.ReLU(inplace=True),
            
#             DepthwiseSeparableConv1d(in_channels=256, out_channels=512, kernel_size=7, padding=3),
#             nn.Dropout1d(0.2),
#             nn.Conv1d(512, 512, kernel_size=3, stride=2, padding=1, bias=False),
#             nn.BatchNorm1d(512),
#             nn.ReLU(inplace=True),
            
#             # 新增一层卷积增强特征提取
#             DepthwiseSeparableConv1d(in_channels=512, out_channels=512, kernel_size=5, padding=2),
#             nn.Dropout1d(0.2),
#         )

#         # 解码器（对应增强容量）
#         self.decoder = nn.Sequential(
#             DepthwiseSeparableConv1d(in_channels=512, out_channels=512, kernel_size=5, padding=2),
#             nn.Dropout1d(0.2),
#             nn.ConvTranspose1d(512, 256, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False),
#             nn.BatchNorm1d(256),
#             nn.ReLU(inplace=True),
            
#             DepthwiseSeparableConv1d(in_channels=256, out_channels=256, kernel_size=7, padding=3),
#             nn.Dropout1d(0.2),
#             nn.ConvTranspose1d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False),
#             nn.BatchNorm1d(128),
#             nn.ReLU(inplace=True),
            
#             DepthwiseSeparableConv1d(in_channels=128, out_channels=128, kernel_size=11, padding=5),
#             nn.Dropout1d(0.2),
#             nn.ConvTranspose1d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False),
#             nn.BatchNorm1d(64),
#             nn.ReLU(inplace=True),
            
#             DepthwiseSeparableConv1d(in_channels=64, out_channels=1, kernel_size=601, padding=300),
#             nn.Sigmoid()
#         )

#     def forward(self, x):
#         B, C, L = x.shape
#         # 周期嵌入+特征拼接
#         periodic_feat = self.periodic_embed(x)
#         x = torch.cat([x, periodic_feat], dim=1)
#         # 编码+注意力
#         x = self.encoder(x)
#         x = self.attention(x)
#         # 解码
#         x = self.decoder(x)
#         return x
class Conv1DResidualModel(nn.Module):
    def __init__(self,samples_per_step=80):
        super().__init__()
        self.periodic_embed = PeriodicEmbedding(embed_dim=64)
        self.attention = ChannelAttention(512)

        # 编码器（增强容量：通道数从64→128起步）
        self.encoder = nn.Sequential(
            DepthwiseSeparableConv1d(in_channels=65, out_channels=128, kernel_size=601, padding=300),
            nn.Dropout1d(0.2),
            nn.Conv1d(128, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),

            DepthwiseSeparableConv1d(in_channels=128, out_channels=256, kernel_size=11, padding=5),
            nn.Dropout1d(0.2),
            nn.Conv1d(256, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),

            DepthwiseSeparableConv1d(in_channels=256, out_channels=512, kernel_size=7, padding=3),
            nn.Dropout1d(0.2),
            nn.Conv1d(512, 512, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),

            DepthwiseSeparableConv1d(in_channels=512, out_channels=512, kernel_size=5, padding=2),
            nn.Dropout1d(0.2),
        )

        # 解码器
        self.decoder = nn.Sequential(
            DepthwiseSeparableConv1d(in_channels=512, out_channels=512, kernel_size=5, padding=2),
            nn.Dropout1d(0.2),
            nn.ConvTranspose1d(512, 256, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),

            DepthwiseSeparableConv1d(in_channels=256, out_channels=256, kernel_size=7, padding=3),
            nn.Dropout1d(0.2),
            nn.ConvTranspose1d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),

            DepthwiseSeparableConv1d(in_channels=128, out_channels=128, kernel_size=11, padding=5),
            nn.Dropout1d(0.2),
            nn.ConvTranspose1d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),

            DepthwiseSeparableConv1d(in_channels=64, out_channels=1, kernel_size=601, padding=300),
            nn.Sigmoid()
        )
        self.samples_per_step = samples_per_step  # 保存每个阶梯的采样点数 

    def forward(self, x):
        B, C, L = x.shape
        # 周期嵌入+特征拼接
        periodic_feat = self.periodic_embed(x)
        x_in = torch.cat([x, periodic_feat], dim=1)

        # 编码+注意力
        feat = self.encoder(x_in)
        feat = self.attention(feat)

        # 解码得到修正残差
        res = self.decoder(feat)

        # 残差学习：输出 = 输入 + 修正残差
        out = x + res
        out_quant = self.quantize_by_samples(out)
        return out_quant
    
    def quantize_by_samples(self, x):
        """
        通过采样点数进行阶梯化处理
        :param x: 网络输出，形状为 [B, 1, L]
        :return: 阶梯化后的输出
        """
        B, C, L = x.shape
        out = x.clone()
        
        # 每隔 samples_per_step 个采样点进行量化
        for i in range(0, L, self.samples_per_step):
            # 将当前阶梯区间的值设置为第一个值，从而形成阶梯
            out[:, :, i:i + self.samples_per_step] = x[:, :, i:i + 1]
        
        return out

# --------------------------
# 6. 训练流程（完整优化）
# --------------------------
def train_model():
    # 1. 加载数据
    data_x, data_y = load_real_data(INPUT_DATA_PATH, OUTPUT_DATA_PATH)

    # 2. 划分训练集/验证集
    full_dataset = SequenceDataset(data_x, data_y)
    train_size = int((1 - VAL_SPLIT) * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(
        full_dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)  # 固定种子确保可复现
    )

    # 3. 数据加载器（训练集增强，验证集不增强）
    train_loader = DataLoader(
        SequenceDataset(train_dataset[:][0].squeeze(1).numpy(), train_dataset[:][1].squeeze(1).numpy(), augment=True),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True  # 加速GPU数据传输
    )
    val_loader = DataLoader(
        SequenceDataset(val_dataset[:][0].squeeze(1).numpy(), val_dataset[:][1].squeeze(1).numpy(), augment=False),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    # 4. 模型初始化+验证输出形状
    model =Conv1DResidualModel().to(device)
    test_input = torch.randn(1, 1, INPUT_LENGTH).to(device)
    with torch.no_grad():
        test_output = model(test_input)
    print(f"\n模型输出形状：{test_output.shape}（期望：(1,1,{INPUT_LENGTH})）")
    assert test_output.shape[2] == INPUT_LENGTH, "模型输出长度错误！"

    # 5. 损失函数+优化器+学习率衰减
    
    criterion = PhaseInvariantLoss(period=2*np.pi)

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY  # L2正则
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        patience=8,
        factor=0.5,
        verbose=True,
        min_lr=1e-6  # 最小学习率
    )

    # 6. 早停相关变量
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_path = os.path.join(MODEL_SAVE_DIR, f"conv1d_best_model_{data_x.shape[0]}samples.pth")
    final_model_path = os.path.join(MODEL_SAVE_DIR, f"conv1d_final_model_{data_x.shape[0]}samples.pth")

    # 7. 训练循环（带进度条）
    print(f"\n开始训练（{EPOCHS}轮，训练集{len(train_dataset)}样本，验证集{len(val_dataset)}样本）...")
    for epoch in range(EPOCHS):
        # --------------------------
        # 训练阶段
        # --------------------------
        model.train()
        total_train_loss = 0.0
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} (Train)")
        for batch_x, batch_y in train_bar:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item() * batch_x.size(0)
            train_bar.set_postfix({"Batch Loss": f"{loss.item():.6f}"})
        train_bar.close()
        avg_train_loss = total_train_loss / len(train_dataset)

        # --------------------------
        # 验证阶段
        # --------------------------
        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            val_bar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} (Val)")
            for batch_x, batch_y in val_bar:
                batch_x = batch_x.to(device, non_blocking=True)
                batch_y = batch_y.to(device, non_blocking=True)
                outputs = model(batch_x)
                val_loss = criterion(outputs, batch_y)
                total_val_loss += val_loss.item() * batch_x.size(0)
                val_bar.set_postfix({"Val Batch Loss": f"{val_loss.item():.6f}"})
        val_bar.close()
        avg_val_loss = total_val_loss / len(val_dataset)

        # --------------------------
        # 学习率衰减+早停判断
        # --------------------------
        scheduler.step(avg_val_loss)  # 基于验证损失调整学习率

        # 保存最优模型
        if avg_val_loss < best_val_loss - MIN_DELTA:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"📌 保存最优模型！当前最优验证损失：{best_val_loss:.6f}")
        else:
            patience_counter += 1
            print(f"⚠️  验证损失未提升，耐心值：{patience_counter}/{PATIENCE}")

        # 打印本轮结果
        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}\n")

        # 早停触发
        if patience_counter >= PATIENCE:
            print(f"\n🎯 早停触发！最优验证损失：{best_val_loss:.6f}")
            break

    # 保存最终模型
    torch.save(model.state_dict(), final_model_path)
    print(f"\n训练完成！")
    print(f"最优模型路径：{best_model_path}")
    print(f"最终模型路径：{final_model_path}")

# --------------------------
# 7. 预测函数（配套使用）
# --------------------------
def predict(new_input_data):
    """
    预测函数：输入原始0~2π的序列，返回预测结果（0~2π）
    new_input_data: numpy数组，形状为(86400,)或(N,86400)
    """
    # 加载模型和缩放因子
    model =Conv1DResidualModel().to(device)
    # best_model_path = os.path.join(MODEL_SAVE_DIR, "conv1d_best_model.pth")
    best_model_path = os.path.join(MODEL_SAVE_DIR, f"conv1d_best_model_{data_x.shape[0]}samples.pth")
    if not os.path.exists(best_model_path):
        raise FileNotFoundError("未找到最优模型！请先训练模型")
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()

    max_val = joblib.load(os.path.join(MODEL_SAVE_DIR, "scale_factor.pkl"))

    # 数据预处理
    if len(new_input_data.shape) == 1:
        new_input_data = new_input_data[np.newaxis, :]  # (1,86400)
    new_input_norm = new_input_data / max_val  # 归一化
    input_tensor = torch.tensor(new_input_norm, dtype=torch.float32).unsqueeze(1).to(device)

    # 预测
    with torch.no_grad():
        output_norm = model(input_tensor).squeeze(1).cpu().numpy()

    # 反归一化
    output_original = output_norm * max_val

    return output_original

# --------------------------
# 主函数
# --------------------------
if __name__ == "__main__":
    # 开始训练（注释此行可单独使用预测功能）
    train_model()

    # 示例：训练完成后预测（需先训练）
    # 选择一个样本输入用于预测（这里使用训练集的第一个样本作为示例）
   

    data_x, data_y = load_real_data(INPUT_DATA_PATH, OUTPUT_DATA_PATH)
    # sample_idx = 0  # 可以根据需要选择不同的样本索引
    # sample_input = data_x[sample_idx]  # 真实输入
    # sample_actual_output = data_y[sample_idx]  # 真实输出

    # # 调用预测函数
    # prediction = predict(sample_input)
    # sample_input_1d = np.ravel(sample_input)
    # prediction_1d = np.ravel(prediction)
    # sample_actual_output_1d = np.ravel(sample_actual_output)

    # # 创建 DataFrame
    # df = pd.DataFrame({
    #     "Input": sample_input_1d,
    #     "Prediction": prediction_1d,
    #     "Actual": sample_actual_output_1d
    # })

    # df.to_excel("result_compare.xlsx", index=False)
    