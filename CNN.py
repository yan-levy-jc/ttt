import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd

# --------------------------
# 1. 设备配置+核心配置（不变）
# --------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

INPUT_LENGTH = 86400  # 你的CSV实际长度，确保和文件一致
BATCH_SIZE = 4
EPOCHS = 50
INPUT_DATA_PATH = "g_psf.csv"  # 必须是CSV格式
OUTPUT_DATA_PATH = "g_ideal.csv"

# --------------------------
# 2. 数据集类（不变）
# --------------------------
class SequenceDataset(Dataset):
    def __init__(self, data_x, data_y):
        self.x = torch.tensor(data_x, dtype=torch.float32).unsqueeze(1)  # (N,1,86400)
        self.y = torch.tensor(data_y, dtype=torch.float32).unsqueeze(1)
    def __len__(self):
        return len(self.x)
    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

# --------------------------
# 3. 关键修改：CSV精准读取函数（确保读到86400个元素）
# --------------------------
def load_real_data(input_path, output_path):
    """CSV专用读取：禁用索引、跳过空行、确保完整读取86400个元素"""
    # 读取CSV的核心参数：
    # index_col=False → 禁用把第一列当索引（避免少一列）
    # skip_blank_lines=True → 跳过空行（避免读取到无效数据）
    # header=None → 没有表头（所有行都是数据）
    df_x = pd.read_csv(
        input_path,
        index_col=False,  # 关键：不把任何列当索引
        skip_blank_lines=True,  # 跳过空行
        header=None,  # 无表头
        dtype=np.float32  # 强制数据类型为float32，避免后续转换错误
    )
    df_y = pd.read_csv(
        output_path,
        index_col=False,
        skip_blank_lines=True,
        header=None,
        dtype=np.float32
    )
    
    # 转置行列（样本数→行，元素→列）
    data_x = df_x.values.transpose()
    data_y = df_y.values.transpose()
    
    # 打印读取后的原始形状（方便排查）
    print(f"读取后原始形状：输入{data_x.shape}，输出{data_y.shape}")
    
    # 验证是否真的是86400个元素（如果还是少，手动补最后一列0，确保长度正确）
    def ensure_full_length(data):
        if data.shape[1] == INPUT_LENGTH:
            print(f"✅ 数据长度正确，无需调整")
            return data
        elif data.shape[1] == INPUT_LENGTH - 1:
            # 少1个元素，补一列0（和文件最后一个元素一致，不影响数据规律）
            padding = np.zeros((data.shape[0], 1), dtype=np.float32)
            data = np.hstack((data, padding))
            print(f"✅ 数据少1个元素，已补全到{INPUT_LENGTH}")
            return data
        else:
            raise ValueError(f"数据长度异常！需{INPUT_LENGTH}，实际{data.shape[1]}")
    
    # 确保输入输出都是86400长度
    data_x = ensure_full_length(data_x)
    data_y = ensure_full_length(data_y)
    



    # 最终验证
    assert data_x.shape[1] == INPUT_LENGTH and data_y.shape[1] == INPUT_LENGTH, "长度仍不匹配！"
    assert data_x.shape[0] == data_y.shape[0], "样本数不一致！"
    assert not np.isnan(data_x).any(), "输入有缺失值！"
    assert not np.isnan(data_y).any(), "输出有缺失值！"
    

        # 核心：归一化（0~2π → 0~1）
    max_val = 2 * np.pi  # 已知数据的最大值
    data_x = data_x / max_val  # 直接除以2π，缩到0~1
    data_y = data_y / max_val  # 输出同步归一化
    
    # （关键）保存归一化的“缩放因子”，后续预测时需要反归一化（还原到0~2π）
    import joblib
    joblib.dump(max_val, "scale_factor.pkl")  # 保存2π，方便后续反推
    
    # 最终验证
    assert data_x.min() >= 0 and data_x.max() <= 1.01, "输入归一化失败！"
    assert data_y.min() >= 0 and data_y.max() <= 1.01, "输出归一化失败！"
    print(f"数据归一化完成！范围：输入[{data_x.min():.3f}, {data_x.max():.3f}]，输出[{data_y.min():.3f}, {data_y.max():.3f}]")
    


    print(f"\n数据读取完成！样本数：{data_x.shape[0]}，每个样本长度：{data_x.shape[1]}")
    return data_x, data_y

# --------------------------
# 4. 模型定义（不变，确保输出86400）
# --------------------------
# class Conv1DModel(nn.Module):
#     def __init__(self):
#         super(Conv1DModel, self).__init__()
#         self.encoder = nn.Sequential(
#             nn.Conv1d(1, 64, kernel_size=7, padding=3),
#             nn.ReLU(inplace=True),
#             nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1),
#             nn.ReLU(inplace=True),
#             nn.Conv1d(64, 128, kernel_size=5, padding=2),
#             nn.ReLU(inplace=True),
#             nn.Conv1d(128, 128, kernel_size=3, stride=2, padding=1),
#             nn.ReLU(inplace=True),
#             nn.Conv1d(128, 256, kernel_size=3, padding=1),
#             nn.ReLU(inplace=True),
#             nn.Conv1d(256, 256, kernel_size=3, stride=2, padding=1),
#             nn.ReLU(inplace=True),
#         )
#         self.decoder = nn.Sequential(
#             nn.ConvTranspose1d(256, 256, kernel_size=3, stride=2, padding=1, output_padding=1),
#             nn.ReLU(inplace=True),
#             nn.Conv1d(256, 128, kernel_size=3, padding=1),
#             nn.ReLU(inplace=True),
#             nn.ConvTranspose1d(128, 128, kernel_size=3, stride=2, padding=1, output_padding=1),
#             nn.ReLU(inplace=True),
#             nn.Conv1d(128, 64, kernel_size=5, padding=2),
#             nn.ReLU(inplace=True),
#             nn.ConvTranspose1d(64, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
#             nn.ReLU(inplace=True),
#             nn.Conv1d(64, 1, kernel_size=7, padding=3),
#         )
#     def forward(self, x):
#         x = self.encoder(x)
#         x = self.decoder(x)
#         return x





# 周期嵌入模块
class PeriodicEmbedding(nn.Module):
    def __init__(self, embed_dim=64, period=2*np.pi):
        super().__init__()
        self.period = period
        self.embed_dim = embed_dim
        self.freqs = nn.Parameter(torch.randn(embed_dim // 2) * 1.0)

    def forward(self, x):
        x = x * self.period  # (B,1,L) → (B,1,L)，还原到0~2π
        freqs = self.freqs.unsqueeze(0).unsqueeze(2)  # (1,32,1)
        x_embed = x * freqs  # (B,32,L)
        x_embed = torch.cat([torch.sin(x_embed), torch.cos(x_embed)], dim=1)  # (B,64,L)
        return x_embed

# 通道注意力模块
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

# 深度可分离卷积模块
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

# 最终优化模型
class Conv1DModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.periodic_embed = PeriodicEmbedding(embed_dim=64)
        self.attention = ChannelAttention(512)

        # 编码器：捕捉局部依赖+周期特征
        self.encoder = nn.Sequential(
            # 周期嵌入+原始序列拼接后，用601深度可分离卷积捕捉局部依赖
            DepthwiseSeparableConv1d(in_channels=65, out_channels=64, kernel_size=601, padding=300),
            nn.Dropout1d(0.1),
            
            nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            
            DepthwiseSeparableConv1d(in_channels=64, out_channels=128, kernel_size=11, padding=5),
            nn.Dropout1d(0.1),
            
            nn.Conv1d(128, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            
            DepthwiseSeparableConv1d(in_channels=128, out_channels=256, kernel_size=7, padding=3),
            nn.Dropout1d(0.1),
            
            nn.Conv1d(256, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            
            nn.Conv1d(256, 512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout1d(0.1),
        )

        # 解码器：还原序列+局部依赖输出
        self.decoder = nn.Sequential(
            nn.Conv1d(512, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout1d(0.1),
            
            nn.ConvTranspose1d(256, 256, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            
            DepthwiseSeparableConv1d(in_channels=256, out_channels=128, kernel_size=7, padding=3),
            nn.Dropout1d(0.1),
            
            nn.ConvTranspose1d(128, 128, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            
            DepthwiseSeparableConv1d(in_channels=128, out_channels=64, kernel_size=11, padding=5),
            nn.Dropout1d(0.1),
            
            nn.ConvTranspose1d(64, 64, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            
            # 最后用601卷积还原局部依赖输出
            DepthwiseSeparableConv1d(in_channels=64, out_channels=1, kernel_size=601, padding=300),
            nn.Sigmoid()
        )

    def forward(self, x):
        B, C, L = x.shape
        # 周期嵌入+特征拼接
        periodic_feat = self.periodic_embed(x)  # (B,64,L)
        x = torch.cat([x, periodic_feat], dim=1)  # (B,65,L)
        # 编码+注意力
        x = self.encoder(x)
        x = self.attention(x)
        # 解码
        x = self.decoder(x)
        return x
# --------------------------
# 5. 训练流程（不变，修正拼写错误）
# --------------------------
if __name__ == "__main__":
    # 读取数据（精准读取CSV，确保86400长度）
    data_x, data_y = load_real_data(INPUT_DATA_PATH, OUTPUT_DATA_PATH)
    
    # 数据集和数据加载器
    dataset = SequenceDataset(data_x, data_y)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # 模型+验证输出长度
    model = Conv1DModel().to(device)
    test_input = torch.randn(1, 1, INPUT_LENGTH).to(device)
    test_output = model(test_input)
    print(f"\n模型输出形状：{test_output.shape}")  # 应输出 (1,1,86400)
    assert test_output.shape[2] == INPUT_LENGTH, "模型输出长度错误！"
    
    # 损失函数+优化器
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=5e-4)
    
    # 训练循环
    print(f"\n开始训练（{EPOCHS}轮，批次大小{BATCH_SIZE}）...")
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for batch_idx, (batch_x, batch_y) in enumerate(dataloader):
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)  # 现在输入输出都是86400，无报错
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * batch_x.size(0)
        
        avg_loss = total_loss / len(dataset)
        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {avg_loss:.6f}")
    
    # 保存模型
    model_path = f"conv1d_86400len_{data_x.shape[0]}samples.pth"
    torch.save(model.state_dict(), model_path)
    print(f"\n模型保存成功！路径：{model_path}")



# import joblib
# import torch
# import numpy as np

# # 1. 加载模型（和之前一致）
# model = Conv1DModel().to(device)
# model.load_state_dict(torch.load("conv1d_best_model.pth"))
# model.eval()

# # 2. 加载归一化的缩放因子（训练时保存的2π）
# max_val = joblib.load("scale_factor.pkl")  # max_val = 2π

# # 3. 处理新输入（假设新输入是0~2π的序列）
# new_input = np.random.rand(86400) * 2 * np.pi  # 模拟新输入（0~2π）
# new_input_norm = new_input / max_val  # 归一化到0~1

# # 4. 模型预测
# new_input_tensor = torch.tensor(new_input_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(1).to(device)
# with torch.no_grad():
#     output_norm = model(new_input_tensor).squeeze().cpu().numpy()  # 预测结果是0~1

# # 5. 反归一化（还原到0~2π）
# output_original = output_norm * max_val  # 关键步骤：乘以2π

# print("预测结果（0~2π）：", output_original)