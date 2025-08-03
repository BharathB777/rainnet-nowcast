# src/model.py
import torch
import torch.nn as nn

class ConvLSTMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size):
        super(ConvLSTMCell, self).__init__()
        self.conv = nn.Conv2d(input_dim + hidden_dim, 4 * hidden_dim, kernel_size, padding=1)

    def forward(self, x, h_prev, c_prev):
        combined = torch.cat([x, h_prev], dim=1)
        cc = self.conv(combined)
        i, f, o, g = torch.split(cc, cc.size(1)//4, dim=1)
        c_next = f.sigmoid() * c_prev + i.sigmoid() * g.tanh()
        h_next = o.sigmoid() * c_next.tanh()
        return h_next, c_next


class RainNet(nn.Module):
    def __init__(self, input_channels=6, hidden_dim=64, num_layers=1):
        super(RainNet, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Encoder: convert input channels to feature maps
        self.encoder = nn.Conv2d(input_channels, hidden_dim, kernel_size=3, padding=1)

        # ConvLSTM layer(s)
        self.convlstm = ConvLSTMCell(hidden_dim, hidden_dim, kernel_size=3)

        # Decoder: predict rainfall
        self.decoder = nn.Conv2d(hidden_dim, 1, kernel_size=1)  # Output: rainfall intensity

    def forward(self, x):
        # x shape: (B, T, H, W, C) → we need (B, T, C, H, W)
        if x.dim() == 5:
            x = x.permute(0, 1, 4, 2, 3)  # → (B, T, C, H, W)

        b, t, c, h, w = x.shape
        h_prev = torch.zeros(b, self.hidden_dim, h, w).to(x.device)
        c_prev = torch.zeros(b, self.hidden_dim, h, w).to(x.device)

        for t in range(t):
            xt = self.encoder(x[:, t])  # Encode input
            h_prev, c_prev = self.convlstm(xt, h_prev, c_prev)  # Update state

        out = self.decoder(h_prev)
        return torch.relu(out)  # Rainfall can't be negative