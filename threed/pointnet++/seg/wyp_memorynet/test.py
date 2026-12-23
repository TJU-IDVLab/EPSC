import torch
import torch.nn as nn
import torch.nn.functional as F

class SparseConv1d(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(SparseConv1d, self).__init__()
        
        self.mlp1 = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(inplace=True)
        )
        
        self.mlp2 = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(inplace=True),

            nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(inplace=True),

            nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(inplace=True),
        )

        self.mlp3 = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(inplace=True)
        )

    def forward(self, x):
        x1 = self.mlp1(x.unsqueeze(0))
        x2 = self.mlp2(x1)
        x3 = self.mlp3(x1+x2)
        return x3.squeeze(0)

class MRM(nn.Module):
    def __init__(self, input_dim=128, hidden_dim=128):
        super(MRM, self).__init__()
        self.Psi_r_x = SparseConv1d(input_dim, hidden_dim)
        self.Psi_r_h = SparseConv1d(input_dim, hidden_dim)
        self.Psi_z_x = SparseConv1d(input_dim, hidden_dim)
        self.Psi_z_h = SparseConv1d(input_dim, hidden_dim)
        # self.Psi_u = SparseConv1d(input_dim, hidden_dim)
        self.Psi_u_x = SparseConv1d(input_dim, hidden_dim)
        self.Psi_u_h = SparseConv1d(input_dim, hidden_dim)

        self.reset_gate = nn.Sigmoid()
        self.update_gate = nn.Tanh()
        self.output_gate = nn.Sigmoid()

    def forward(self, X_F_t, H_F_t_1):
        r_t = self.reset_gate(self.Psi_r_x(X_F_t) + self.Psi_r_h(H_F_t_1))
        z_t = self.reset_gate(self.Psi_z_x(X_F_t) + self.Psi_z_h(H_F_t_1))
        hat_H_F_t = self.update_gate(self.Psi_u_x(X_F_t) + r_t * self.Psi_u_h(H_F_t_1))
        H_F_t = hat_H_F_t * z_t + H_F_t_1 * (1 - z_t)
        
        return H_F_t
    


input_dim = 256  # Dimension of input features
hidden_dim = 128  # Number of features in the memory
X_F_t = torch.randn(128, 256)  # Current observation embeddings
H_F_t_1 = torch.randn(128, 256)  # Previous latent memory embeddings

# model = SparseConv1d(128, 128)
# model(X_F_t)

model = MRM(128, 128)
model(X_F_t, H_F_t_1)