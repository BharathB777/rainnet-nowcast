import torch
import torch.nn as nn

class ConvLSTMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size):
        super(ConvLSTMCell, self).__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(input_dim + hidden_dim, 4 * hidden_dim, kernel_size, padding=padding)

    def forward(self, input_tensor, h_cur, c_cur):
        combined = torch.cat([input_tensor, h_cur], dim=1)  # [B, input_dim + hidden_dim, H, W]
        conv_output = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.chunk(conv_output, 4, dim=1)
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)
        c_next = f * c_cur + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next

class RainNet(nn.Module):
    def __init__(self, input_channels=1, hidden_dim=64, output_channels=1, kernel_size=3):
        super(RainNet, self).__init__()
        self.encoder = nn.Conv2d(input_channels, hidden_dim, kernel_size=3, padding=1)
        self.convlstm = ConvLSTMCell(hidden_dim, hidden_dim, kernel_size)
        self.decoder = nn.Conv2d(hidden_dim, output_channels, kernel_size=1)

    def forward(self, x):
        # x: [B, T, C, H, W]
        B, T, C, H, W = x.size()
        h, c = None, None
        for t in range(T):
            xt = x[:, t, :, :, :] if x.dim() == 5 else x[:, 0, :, :, :]  # handles single timestep
 # [B, C, H, W]
            enc = self.encoder(xt)  # [B, hidden_dim, H, W]
            if h is None:
                h = torch.zeros_like(enc)
                c = torch.zeros_like(enc)
            h, c = self.convlstm(enc, h, c)
        out = self.decoder(h)  # [B, 1, H, W]
        return out
